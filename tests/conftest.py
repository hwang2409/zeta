from __future__ import annotations

import asyncio
import gc
import os
import stat
import sys
import threading
import traceback
import weakref
from collections import Counter
from collections.abc import Generator
from functools import wraps
from importlib import import_module
from pathlib import Path
from statistics import median

import httpx
import pytest

_TEST_SITE_PACKAGES = Path(__file__).parent.resolve()
_REPOSITORY_ROOT = _TEST_SITE_PACKAGES.parent
_IS_REPOSITORY_TESTS = (_REPOSITORY_ROOT / "pyproject.toml").is_file()
pytest_plugins = (
    ("pytester", "tests.support.fake_backend", "tests.support.exit_watchdog")
    if _IS_REPOSITORY_TESTS
    else ()
)


def _is_repository_test_path(path: Path) -> bool:
    return (
        path.is_relative_to(_REPOSITORY_ROOT)
        and "tests" in path.relative_to(_REPOSITORY_ROOT).parts
    )


_OWNER_COUNTS = None
_OWNER_COUNT_GROUPS = []
_OWNER_LEAK_BASELINE = _TEST_SITE_PACKAGES / "owner_leak_ratchet.txt"


@pytest.fixture(autouse=True)
def reset_process_update_monitor(monkeypatch: pytest.MonkeyPatch) -> None:
    from zeta.runtime import update_notice

    # test-contract: seam Reset process-global update state between tests.
    monkeypatch.setattr(update_notice, "_process_monitor", None)


@pytest.fixture(autouse=True)
def stop_sandbox_denial_monitor():
    """Stop the process-wide sandbox denial stream after each test, so no test inherits its pipes."""
    yield
    from zeta.core.process import sandbox_denials

    if (monitor := sandbox_denials._monitor) is not None:
        monitor.close()
        sandbox_denials._monitor = None


@pytest.fixture(autouse=True)
def quiet_resource_notice(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep the clock-dependent resources line out of exact transcripts.

    tests/test_resource_notice.py overrides this fixture to exercise it.
    """
    from zeta.runtime.loop.resource_notice import ResourceNotice

    async def none(self: ResourceNotice, loop: object) -> None:
        del self, loop

    # test-contract: seam the resources line depends on wall-clock time and account files
    monkeypatch.setattr(ResourceNotice, "due", none)


def pytest_sessionstart(session: pytest.Session) -> None:
    global _OWNER_COUNTS
    if not _IS_REPOSITORY_TESTS:
        # Probe conftests inherit the outer isolation, but still measure FDs.
        import_module("zeta.server.approval_settlement.owner")
        return
    import zeta

    imported = Path(zeta.__file__).resolve()
    source = (_REPOSITORY_ROOT / "src").resolve()
    if not imported.is_relative_to(source):
        pytest.exit(
            f"wrong zeta import: {imported}; expected source under {source}. "
            f"run uv run pytest from the worktree root or set PYTHONPATH={source}",
            returncode=2,
        )
    # Load the approval fixture's dependencies after isolation and before FD accounting.
    import_module("zeta.server.approval_settlement.owner")
    is_xdist_controller = (
        bool(getattr(session.config.option, "numprocesses", None))
        and not hasattr(session.config, "workerinput")
    )
    if not is_xdist_controller:
        from tests.support.owner_counts import OwnerCounts

        _OWNER_COUNTS = OwnerCounts()
        _OWNER_COUNTS.install()


def pytest_collection_modifyitems(
    config: pytest.Config, items: list[pytest.Item]
) -> None:
    if not _IS_REPOSITORY_TESTS or not config.pluginmanager.hasplugin("asyncio"):
        return
    for item in items:
        path = item.path.resolve()
        # These modules patch process-wide clock/config during fixture teardown.
        if path.is_relative_to(_TEST_SITE_PACKAGES) and path.name == "test_tui.py":
            item.fixturenames.append("bootstrap_tui_storage_format")
        elif (
            path.is_relative_to(_TEST_SITE_PACKAGES)
            and path.name != "test_test_environment.py"
        ):
            item.fixturenames.append("close_direct_test_runtime_owners")


_FD_GROWTH: list[tuple[int, str, str]] = []
_FD_BREACHES: list[str] = []
_FD_WORKER_BREACHES: list[str] = []
# Leave 25% of FD_SETSIZE free for pytest, xdist, and a test's active work.
_FD_HIGH_WATER = 768
# Covers stable pytest/plugin drift while rejecting repeated small test leaks.
_FD_SESSION_BUDGET = 32
_FD_START_COUNT: int | None = None
_FD_RETAINED_COUNTS: list[int] = []
_FD_RETAINED_MAX: tuple[str, int, int, tuple[str, ...]] | None = None
_FD_OWNERS: dict[int, tuple[str, str]] = {}
_OS_LISTDIR = os.listdir
_OS_FSTAT = os.fstat


def _describe_fd(descriptor: int, directory: str) -> str:
    try:
        target = os.readlink(f"{directory}/{descriptor}")
    except OSError:
        target = "unknown"
    try:
        mode = os.fstat(descriptor).st_mode
    except OSError:
        return target
    kind = next(
        (
            name
            for predicate, name in (
                (stat.S_ISREG, "file"),
                (stat.S_ISDIR, "directory"),
                (stat.S_ISFIFO, "pipe"),
                (stat.S_ISSOCK, "socket"),
                (stat.S_ISCHR, "character-device"),
            )
            if predicate(mode)
        ),
        "other",
    )
    return f"{target} ({kind})"


def _group_fds_by_path_prefix(descriptions: tuple[str, ...]) -> str:
    targets = (description.rsplit(" (", 1)[0] for description in descriptions)
    groups = Counter(
        str(Path(target).parent) if "/" in target else target for target in targets
    )
    return "; ".join(f"{prefix} (+{count})" for prefix, count in groups.most_common())


def _open_file_descriptors() -> dict[int, str]:
    for directory in ("/proc/self/fd", "/dev/fd"):
        try:
            names = _OS_LISTDIR(directory)
        except OSError:
            continue
        descriptors = {}
        for name in names:
            try:
                descriptor = int(name)
                _OS_FSTAT(descriptor)
            except (OSError, ValueError):
                continue
            descriptors[descriptor] = _describe_fd(descriptor, directory)
        return descriptors
    return {}


def _collect_and_release() -> None:
    """Collect garbage, then run the releases its finalizers only queue.

    A finalizer queues its lease close for the next storage call (or exit), so
    without the drain a collected owner's descriptors still count as retained.
    """
    from zeta.locking._lease_release import drain_releases

    gc.collect()
    drain_releases()


def _update_fd_owners(after: dict[int, str], nodeid: str) -> None:
    for descriptor in tuple(_FD_OWNERS):
        if descriptor not in after:
            del _FD_OWNERS[descriptor]
    for descriptor, description in after.items():
        previous = _FD_OWNERS.get(descriptor)
        if previous is None or previous[0] != description:
            _FD_OWNERS[descriptor] = (description, nodeid)


_GET_RUNNING_LOOP = asyncio.get_running_loop
# prompt_toolkit imports `input.vt100` lazily and binds `from asyncio import get_running_loop`
# then; import it now so no test-time patch can become its loop for the whole worker (ZETA-527).
if sys.platform != "win32":
    import_module("prompt_toolkit.input.vt100")


@pytest.hookimpl(wrapper=True)
def pytest_runtest_call(item: pytest.Item):
    """Fail a test that replaced the process-wide `asyncio.get_running_loop`.

    Modules imported while it is replaced bind the fake for the whole worker:
    prompt_toolkit imports `input.vt100` (`from asyncio import get_running_loop`)
    on first use, and every later TUI input then attaches to the fake loop and
    never reads a key (ZETA-527).
    """
    result = yield
    if asyncio.get_running_loop is not _GET_RUNNING_LOOP:
        raise AssertionError(
            f"{item.nodeid} replaced asyncio.get_running_loop process-wide; patch the module"
            " under test instead: monkeypatch.setattr(module, 'asyncio',"
            " SimpleNamespace(**{**vars(asyncio), 'get_running_loop': fake}))"
        )
    return result


@pytest.hookimpl(hookwrapper=True, tryfirst=True)
def pytest_runtest_protocol(item: pytest.Item, nextitem: pytest.Item | None):
    """Report retained fds and stop workers before they approach FD_SETSIZE."""
    del nextitem
    global _FD_RETAINED_MAX, _FD_START_COUNT
    if _OWNER_COUNTS is not None:
        _OWNER_COUNTS.node_start(item.nodeid)
    before = _open_file_descriptors()
    if _FD_START_COUNT is None:
        _FD_START_COUNT = len(before)
        _FD_OWNERS.update(
            (descriptor, (description, "pre-suite"))
            for descriptor, description in before.items()
        )
    yield
    if _OWNER_COUNTS is not None:
        _OWNER_COUNTS.node_finish(item.nodeid)
    after = _open_file_descriptors()
    previous_count = _FD_RETAINED_COUNTS[-1] if _FD_RETAINED_COUNTS else _FD_START_COUNT
    if previous_count is not None and len(after) > previous_count:
        _collect_and_release()
        after = _open_file_descriptors()
    _update_fd_owners(after, item.nodeid)
    added = tuple(after[fd] for fd in sorted(after.keys() - before.keys()))
    grouped = _group_fds_by_path_prefix(added)
    _FD_GROWTH.append((len(added), item.nodeid, grouped))
    if added:
        print(f"fd-retained nodeid={item.nodeid} grouped=[{grouped}]", flush=True)
    highest = max(after, default=-1)
    if _FD_RETAINED_MAX is None or len(after) > _FD_RETAINED_MAX[1]:
        _FD_RETAINED_MAX = (item.nodeid, len(after), highest, added)
    _FD_RETAINED_COUNTS.append(len(after))
    if highest >= _FD_HIGH_WATER:
        breach = (
            f"{item.nodeid} reached fd {highest} (limit {_FD_HIGH_WATER - 1}); "
            f"grouped=[{grouped or 'none'}]"
        )
        _FD_BREACHES.append(breach)
        print(f"fd-breach {breach}", flush=True)
        item.session.shouldstop = breach


def _format_retained_counts() -> str:
    if not _FD_RETAINED_COUNTS:
        return "start=0 end=0 max=0 q1_median=0.0 q4_median=0.0"
    quarter = max(1, len(_FD_RETAINED_COUNTS) // 4)
    start = _FD_START_COUNT if _FD_START_COUNT is not None else 0
    return (
        f"start={start} end={_FD_RETAINED_COUNTS[-1]} "
        f"max={max(_FD_RETAINED_COUNTS)} "
        f"q1_median={median(_FD_RETAINED_COUNTS[:quarter]):.1f} "
        f"q4_median={median(_FD_RETAINED_COUNTS[-quarter:]):.1f}"
    )


def _format_retained_max() -> str:
    if _FD_RETAINED_MAX is None:
        return "none"
    nodeid, count, highest, added = _FD_RETAINED_MAX
    grouped = _group_fds_by_path_prefix(added) if added else "none"
    return f"nodeid={nodeid} open={count} highest={highest} added_grouped={grouped}"


def _fd_summary() -> str:
    worker = os.environ.get("PYTEST_XDIST_WORKER", "master")
    persistent_owners = Counter(owner for _description, owner in _FD_OWNERS.values())
    persistent = "; ".join(
        f"{nodeid} (+{count})" for nodeid, count in persistent_owners.most_common(5)
    )
    top = sorted(_FD_GROWTH, reverse=True)[:5]
    offenders = "; ".join(
        f"{nodeid} (+{count}, grouped=[{grouped or 'none'}])"
        for count, nodeid, grouped in top
    )
    breach = _FD_BREACHES[0] if _FD_BREACHES else "none"
    return (
        f"fd-summary worker={worker} retained_open=[{_format_retained_counts()}] "
        f"retained_max=[{_format_retained_max()}] "
        f"persistent_owners=[{persistent}] "
        f"top_retained_additions=[{offenders}] breach=[{breach}]"
    )


def _finish_owner_counts(session: pytest.Session) -> None:
    from tests.support.owner_counts import gate_failures, merge_rows, write_rows

    errors = []
    if _OWNER_COUNTS is not None:
        owner_rows = _OWNER_COUNTS.rows()
        _OWNER_COUNTS.uninstall()
    else:
        try:
            owner_rows = merge_rows(_OWNER_COUNT_GROUPS)
        except ValueError as exc:
            errors.append(str(exc))
            owner_rows = []
    worker_output = getattr(session.config, "workeroutput", None)
    if worker_output is not None:
        worker_output["owner_count_rows"] = owner_rows
    else:
        if observed_path := os.environ.get("ZETA_OWNER_COUNTS"):
            write_rows(Path(observed_path), owner_rows)
        errors.extend(gate_failures(owner_rows, _OWNER_LEAK_BASELINE))
        if errors:
            print("\n" + "\n".join(errors), flush=True)
            session.exitstatus = pytest.ExitCode.TESTS_FAILED


def pytest_sessionfinish(session: pytest.Session, exitstatus: int) -> None:
    del exitstatus
    if _IS_REPOSITORY_TESTS:
        _finish_owner_counts(session)

    _collect_and_release()
    end = _open_file_descriptors()
    _update_fd_owners(end, "session-finish")
    _FD_RETAINED_COUNTS.append(len(end))
    start = _FD_START_COUNT if _FD_START_COUNT is not None else len(end)
    growth = len(end) - start
    if growth > _FD_SESSION_BUDGET:
        _FD_BREACHES.append(
            f"worker retained {growth} descriptors "
            f"(budget {_FD_SESSION_BUDGET}); top tests are in top_retained_additions"
        )
    summary = _fd_summary()
    if _FD_BREACHES or _FD_WORKER_BREACHES:
        session.exitstatus = pytest.ExitCode.TESTS_FAILED
    worker_output = getattr(session.config, "workeroutput", None)
    if worker_output is not None:
        worker_output["fd_summary"] = summary
        worker_output["fd_breach"] = bool(_FD_BREACHES)
    else:
        for breach in _FD_WORKER_BREACHES:
            print(f"fd-breach {breach}", flush=True)
        if _FD_RETAINED_MAX is not None:
            print(summary, flush=True)


@pytest.hookimpl(optionalhook=True)
def pytest_testnodedown(node, error) -> None:
    del error
    # A crashed worker goes down without workeroutput; xdist reports the crash.
    worker_output = getattr(node, "workeroutput", None) or {}
    owner_rows = worker_output.get("owner_count_rows")
    if owner_rows is not None:
        _OWNER_COUNT_GROUPS.append(owner_rows)
    summary = worker_output.get("fd_summary")
    if summary is not None:
        print(summary, flush=True)
        if worker_output.get("fd_breach"):
            _FD_WORKER_BREACHES.append(summary)


@pytest.fixture
def bootstrap_tui_storage_format(monkeypatch: pytest.MonkeyPatch):
    from zeta.core.session import SessionManager
    from zeta.core.store import ConversationStore
    from zeta.locking._lease_release import drain_releases
    from zeta.storage_format import advance, open_writer
    from zeta.tools import ToolRegistry

    stores = []
    managers = []
    registries = []
    store_init = ConversationStore.__init__
    manager_init = SessionManager.__init__
    registry_init = ToolRegistry.__init__

    def open_test_writer(home: Path):
        home.mkdir(mode=0o700, parents=True, exist_ok=True)
        if not (home / "storage-format.json").exists():
            advance(home, expected_epoch=0)
        result = []
        thread = threading.Thread(target=lambda: result.append(open_writer(home)))
        thread.start()
        thread.join(timeout=10)
        if thread.is_alive():
            raise TimeoutError("test storage writer did not open within 10 seconds")
        return result[0]

    @wraps(store_init)
    def tracked_store_init(store, *args, **kwargs):
        root_value = args[0] if args else kwargs.get("session_dir")
        root = (
            Path(root_value)
            if root_value is not None
            else Path(os.environ["ZETA_HOME"]) / "sessions"
        )
        home = root
        while home.name != "sessions" and home != home.parent:
            home = home.parent
        lease = open_test_writer(
            home.parent if home.name == "sessions" else root.parent
        )
        try:
            store_init(store, *args, **kwargs)
            stores.append(store)
        finally:
            lease.close()

    @wraps(manager_init)
    def tracked_manager_init(manager, *args, **kwargs):
        home = (
            Path(args[0])
            if args and args[0] is not None
            else Path(os.environ["ZETA_HOME"])
        )
        lease = open_test_writer(home)
        try:
            manager_init(manager, *args, **kwargs)
            managers.append(manager)
        finally:
            lease.close()

    @wraps(registry_init)
    def tracked_registry_init(registry, *args, **kwargs):
        registry_init(registry, *args, **kwargs)
        registries.append(registry)

    # test-contract: seam tracks and closes stores created by tests
    monkeypatch.setattr(ConversationStore, "__init__", tracked_store_init)
    # test-contract: seam tracks and closes session managers created by tests
    monkeypatch.setattr(SessionManager, "__init__", tracked_manager_init)
    # test-contract: seam tracks and closes tool registries created by tests
    monkeypatch.setattr(ToolRegistry, "__init__", tracked_registry_init)
    yield
    for registry in reversed(registries):
        if not registry._closed:
            try:
                asyncio.run(registry.close())
            except (AttributeError, RuntimeError):
                pass
    for store in reversed(stores):
        if not store._closed:
            store.close()
    for manager in reversed(managers):
        manager._release_storage_lease()
    drain_releases()  # the manager finalizer only queues its release


@pytest.fixture
async def close_direct_test_runtime_owners(monkeypatch: pytest.MonkeyPatch):
    """Close runtime owners constructed during repository tests."""
    from tests.support.owned import await_or_fail, close_owned_app
    from tests.support.owner_counts import SAFETY_NET_CLOSING
    from zeta.accounts import AccountStore
    from zeta.core.checkpoints.workspace import WorkspaceSnapshotStore
    from zeta.core.session import SessionManager
    from zeta.core.store import ConversationStore
    from zeta.memory.auto import AutoMemoryReconciler
    from zeta.project_registry import ProjectRegistry
    from zeta.runtime.loop import AgentLoop
    from zeta.server import ZetaServer
    from zeta.storage_format import open_writer
    from zeta.tools import ToolRegistry
    from zeta.tools._shared.process import BackgroundTaskRegistry
    from zeta.tui.app import TUIApp

    loops: list[AgentLoop] = []
    stores: list[ConversationStore] = []
    composed_stores: weakref.WeakSet[ConversationStore] = weakref.WeakSet()
    managers: list[SessionManager] = []
    memory_reconcilers: list[AutoMemoryReconciler] = []
    workspaces: list[WorkspaceSnapshotStore] = []
    registries: list[ToolRegistry] = []
    servers: list[ZetaServer] = []
    closed_servers: set[ZetaServer] = set()
    apps: list[TUIApp] = []
    closed_apps: weakref.WeakSet[TUIApp] = weakref.WeakSet()
    test_home_leases = {}
    loop_init = AgentLoop.__init__
    loop_close = AgentLoop.close
    store_init = ConversationStore.__init__
    manager_init = SessionManager.__init__
    project_registry_init = ProjectRegistry.__init__
    account_store_init = AccountStore.__init__
    memory_reconciler_init = AutoMemoryReconciler.__init__

    @wraps(loop_init)
    def tracked_loop_init(loop, *args, **kwargs):
        loop_init(loop, *args, **kwargs)
        loops.append(loop)

    workspace_init = WorkspaceSnapshotStore.__init__
    registry_init = ToolRegistry.__init__
    background_init = BackgroundTaskRegistry.__init__
    server_init = ZetaServer.__init__
    server_close = ZetaServer.close
    app_init = TUIApp.__init__
    app_close = TUIApp.close
    store_close = ConversationStore.close
    registry_close = ToolRegistry.close

    def ensure_format(home: Path) -> None:
        canonical = home.resolve()
        if canonical not in test_home_leases:
            result = []
            error: list[BaseException] = []

            def open_test_writer() -> None:
                try:
                    result.append(open_writer(home))
                except BaseException as exc:  # noqa: BLE001 - preserve thread errors
                    error.append(exc)

            thread = threading.Thread(target=open_test_writer)
            thread.start()
            thread.join(timeout=10)
            if thread.is_alive():
                raise TimeoutError("test storage writer did not open within 10 seconds")
            if error:
                raise error[0]
            test_home_leases[canonical] = result[0]

    @wraps(store_init)
    def tracked_store_init(store, *args, **kwargs):
        root_value = args[0] if args else kwargs.get("session_dir")
        root = (
            Path(root_value)
            if root_value is not None
            else Path(os.environ["ZETA_HOME"]) / "sessions"
        )
        home = root
        while home.name != "sessions" and home != home.parent:
            home = home.parent
        # A store given a lease never opens its own home; pre-opening one here
        # would make a snapshot's temp parent (often the temp root) a home.
        if kwargs.get("_storage_lease") is None:
            ensure_format(home.parent if home.name == "sessions" else root.parent)
        store_init(store, *args, **kwargs)
        caller = Path(sys._getframe(1).f_code.co_filename).resolve()
        if _is_repository_test_path(caller):
            stores.append(store)
        else:
            composed_stores.add(store)

    @wraps(manager_init)
    def tracked_manager_init(manager, *args, **kwargs):
        home = (
            Path(args[0])
            if args and args[0] is not None
            else Path(os.environ["ZETA_HOME"])
        )
        ensure_format(home)
        manager_init(manager, *args, **kwargs)
        managers.append(manager)

    def on_event_loop() -> bool:
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return False
        return True

    @wraps(project_registry_init)
    def tracked_project_registry_init(registry, *args, **kwargs):
        if on_event_loop():
            root = Path(args[0] if args else kwargs["root"])
            ensure_format(root.parent)
        project_registry_init(registry, *args, **kwargs)

    @wraps(account_store_init)
    def tracked_account_store_init(store, *args, **kwargs):
        home = Path(args[0] if args else kwargs["home"]).expanduser().absolute()
        ensure_format(home)
        account_store_init(store, *args, **kwargs)

    @wraps(memory_reconciler_init)
    def tracked_memory_reconciler_init(reconciler, *args, **kwargs):
        memory_reconciler_init(reconciler, *args, **kwargs)
        memory_reconcilers.append(reconciler)

    @wraps(workspace_init)
    def tracked_workspace_init(workspace, *args, **kwargs):
        session_dir = Path(args[0])
        home = session_dir.parent
        while home.name != "sessions" and home != home.parent:
            home = home.parent
        if kwargs.get("storage_lease") is None:
            ensure_format(home.parent if home.name == "sessions" else session_dir.parent)
        workspace_init(workspace, *args, **kwargs)
        workspaces.append(workspace)

    @wraps(background_init)
    def tracked_background_init(background, *args, **kwargs):
        session_dir = kwargs.get("session_dir")
        if session_dir is not None and kwargs.get("storage_lease") is None:
            session_path = Path(session_dir)
            home = session_path.parent
            while home.name != "sessions" and home != home.parent:
                home = home.parent
            home = home.parent if home.name == "sessions" else session_path.parent
            ensure_format(home)
            kwargs["storage_lease"] = test_home_leases[home.resolve()]
        background_init(background, *args, **kwargs)

    @wraps(registry_init)
    def tracked_registry_init(registry, *args, **kwargs):
        registry_init(registry, *args, **kwargs)
        registries.append(registry)

    @wraps(server_init)
    def tracked_server_init(server, *args, **kwargs):
        server_init(server, *args, **kwargs)
        servers.append(server)

    @wraps(app_init)
    def tracked_app_init(app, *args, **kwargs):
        app_init(app, *args, **kwargs)
        apps.append(app)

    @wraps(app_close)
    async def tracked_app_close(app, *args, **kwargs):
        await app_close(app, *args, **kwargs)
        closed_apps.add(app)
        if app in apps:
            apps.remove(app)

    @wraps(server_close)
    async def tracked_server_close(server, *args, **kwargs):
        await server_close(server, *args, **kwargs)
        closed_servers.add(server)

    # test-contract: seam tracks and closes loops created by tests
    monkeypatch.setattr(AgentLoop, "__init__", tracked_loop_init)
    # test-contract: seam tracks and closes stores created by tests
    monkeypatch.setattr(ConversationStore, "__init__", tracked_store_init)
    # test-contract: seam tracks and closes session managers created by tests
    monkeypatch.setattr(SessionManager, "__init__", tracked_manager_init)
    # test-contract: seam acquires the test home lease before direct registry setup
    monkeypatch.setattr(ProjectRegistry, "__init__", tracked_project_registry_init)
    # test-contract: seam acquires the test home lease before direct account setup
    monkeypatch.setattr(AccountStore, "__init__", tracked_account_store_init)
    # test-contract: seam tracks process-owned resources created across tests
    monkeypatch.setattr(
        AutoMemoryReconciler, "__init__", tracked_memory_reconciler_init
    )
    # test-contract: seam tracks and closes workspace stores created by tests
    monkeypatch.setattr(WorkspaceSnapshotStore, "__init__", tracked_workspace_init)
    # test-contract: seam tracks and closes tool registries created by tests
    monkeypatch.setattr(ToolRegistry, "__init__", tracked_registry_init)
    # test-contract: seam tracks and closes background registries created by tests
    monkeypatch.setattr(BackgroundTaskRegistry, "__init__", tracked_background_init)
    # test-contract: seam tracks and closes servers created by tests
    monkeypatch.setattr(ZetaServer, "__init__", tracked_server_init)
    # test-contract: seam records successful server closes for idempotent teardown
    monkeypatch.setattr(ZetaServer, "close", tracked_server_close)
    # test-contract: seam tracks and closes apps created by tests
    monkeypatch.setattr(TUIApp, "__init__", tracked_app_init)
    # test-contract: seam records successful app closes for idempotent teardown
    monkeypatch.setattr(TUIApp, "close", tracked_app_close)
    yield
    closing = SAFETY_NET_CLOSING.set(True)
    try:
        first_error: BaseException | None = None

        # Apps own loops and stores, so close them before those lower-level owners.
        for app in reversed(apps.copy()):
            if app not in closed_apps:
                try:
                    await await_or_fail(close_owned_app(app), what="TUIApp.close")
                except BaseException as exc:  # noqa: BLE001 - close every owner
                    if first_error is None:
                        first_error = exc

        async def close_server(server: ZetaServer) -> None:
            nonlocal first_error
            try:
                await await_or_fail(server.close(), what="ZetaServer.close")
            except BaseException as exc:  # noqa: BLE001 - close every owner
                if first_error is None:
                    first_error = exc

        for server in reversed(servers):
            if server not in closed_servers:
                await close_server(server)
        for reconciler in reversed(memory_reconcilers):
            try:
                await reconciler.close()
            except Exception:  # noqa: BLE001,S110 - test cleanup is best effort
                pass
        for loop in reversed(loops):
            if not loop._closed:
                try:
                    await loop_close(loop)
                except Exception:  # noqa: BLE001,S110 - test cleanup is best effort
                    pass
                except BaseException as exc:  # noqa: BLE001 - close every owner
                    # A task stranded on a finished event loop re-raises its
                    # CancelledError here; report it as the test's leak.
                    if first_error is None:
                        first_error = exc
        for registry in reversed(registries):
            if not registry._closed:
                try:
                    await registry_close(registry)
                except Exception:  # noqa: BLE001,S110 - test cleanup is best effort
                    pass
        for store in reversed((*stores, *composed_stores)):
            if not store._closed:
                try:
                    store_close(store)
                except Exception:  # noqa: BLE001,S110 - test cleanup is best effort
                    pass
        for workspace in reversed(workspaces):
            try:
                workspace.close()
            except Exception:  # noqa: BLE001,S110 - test cleanup is best effort
                pass
        for manager in reversed(managers):
            manager._release_storage_lease()
        for lease in test_home_leases.values():
            lease.close()
        if isinstance(first_error, asyncio.CancelledError):
            # pytest's teardown stops at a BaseException and skips the later
            # finalizers (monkeypatch undo), so one leak would fail the worker.
            raise RuntimeError("a test owner close was cancelled") from first_error  # noqa: TRY004 - an owner failure, not a type error
        if first_error is not None:
            raise first_error
    finally:
        SAFETY_NET_CLOSING.reset(closing)


@pytest.fixture
async def close_direct_test_agent_loops(monkeypatch: pytest.MonkeyPatch):
    """Close AgentLoops whose constructor caller is test code, never src/zeta."""
    from zeta.runtime.loop import AgentLoop
    from zeta.tools import ToolRegistry

    loops: list[AgentLoop] = []
    loop_init = AgentLoop.__init__
    loop_close = AgentLoop.close
    registry_close = ToolRegistry.close

    @wraps(loop_init)
    def tracked_init(loop, *args, **kwargs):
        loop_init(loop, *args, **kwargs)
        caller = Path(sys._getframe(1).f_code.co_filename).resolve()
        if _is_repository_test_path(caller):
            loops.append(loop)

    monkeypatch.setattr(AgentLoop, "__init__", tracked_init)
    yield
    for loop in reversed(loops):
        if not loop._closed:
            await loop_close(loop)
        if not loop.tool_registry._closed:
            await registry_close(loop.tool_registry)
        if not loop.store._closed:
            loop.store.close()


@pytest.fixture(autouse=True)
def blocking_session_locks_leave_event_loop(
    monkeypatch: pytest.MonkeyPatch,
    request: pytest.FixtureRequest,
) -> Generator[None, None, None]:
    """Make every test catch direct blocking session access on an event loop."""
    from zeta.core import session_files
    from zeta.core.session_execution import retention_access
    from zeta.session_retention.activation import RetentionActivationOwner

    original = session_files.require_off_loop_lock
    acquire = retention_access.acquire_after_retention_yield
    allow_on_loop = request.node.get_closest_marker("retention_on_loop_allowed") is not None
    active_owners: set[RetentionActivationOwner] = set()
    original_start = RetentionActivationOwner.start
    original_stop = RetentionActivationOwner.stop

    def track_start(owner: RetentionActivationOwner):
        active_owners.add(owner)
        return original_start(owner)

    async def track_stop(owner: RetentionActivationOwner):
        try:
            await original_stop(owner)
        finally:
            active_owners.discard(owner)

    monkeypatch.setattr(RetentionActivationOwner, "start", track_start)
    monkeypatch.setattr(RetentionActivationOwner, "stop", track_stop)

    def guarded_acquire(*args, **kwargs):
        if active_owners and not allow_on_loop:
            try:
                asyncio.get_running_loop()
            except RuntimeError:
                pass
            else:
                tests_caller = False
                production_caller = False
                for frame in traceback.extract_stack()[:-1]:
                    path = Path(frame.filename).resolve()
                    zeta_path = _REPOSITORY_ROOT / "src" / "zeta"
                    if path.is_relative_to(zeta_path / "server") or path.is_relative_to(zeta_path / "agent"):
                        production_caller = True
                    if path.is_relative_to(_TEST_SITE_PACKAGES) and path.name != "conftest.py":
                        tests_caller = True
                if tests_caller and not production_caller:
                    raise RuntimeError(
                        "retention lock requested on an asyncio event-loop thread; "
                        "use asyncio.to_thread"
                    )
        return acquire(*args, **kwargs)

    monkeypatch.setattr(retention_access, "acquire_after_retention_yield", guarded_acquire)

    def guard(kind: str, error=RuntimeError) -> None:
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            original(kind, error)
            return
        if not active_owners or allow_on_loop:
            original(kind, error)
            return
        raise error(
            f"{kind} lock requested on an asyncio event-loop thread; "
            "use asyncio.to_thread"
        )

    monkeypatch.setattr(session_files, "require_off_loop_lock", guard)
    yield


@pytest.fixture(autouse=True)
def approval_settlement_tasks_do_not_leak(
    monkeypatch: pytest.MonkeyPatch,
):
    from zeta.server.approval_settlement.owner import TaskOwner

    tasks: list[asyncio.Task[object]] = []
    original_start = TaskOwner.start

    def track_start(
        owner: TaskOwner, key: object, operation: object, kind: str, *, disposition: asyncio.Future[bool] | None = None
    ) -> asyncio.Task[object]:
        task = original_start(owner, key, operation, kind, disposition=disposition)  # type: ignore[arg-type]
        tasks.append(task)
        return task

    monkeypatch.setattr(TaskOwner, "start", track_start)
    yield
    unfinished = [task for task in tasks if not task.done()]
    assert not unfinished, f"approval settlement tasks outlived the test: {unfinished!r}"
    unretrieved = [task for task in tasks if not task.cancelled() and task._log_traceback]
    assert not unretrieved, (
        "approval settlement tasks ended with unretrieved exceptions: "
        f"{unretrieved!r}"
    )


@pytest.fixture(autouse=True)
def block_real_http_connections(monkeypatch: pytest.MonkeyPatch) -> None:
    def blocked_sync(
        self: httpx.HTTPTransport, request: httpx.Request
    ) -> httpx.Response:
        del self, request
        raise AssertionError("real network connections are forbidden in tests")

    async def blocked_async(
        self: httpx.AsyncHTTPTransport, request: httpx.Request
    ) -> httpx.Response:
        del self, request
        raise AssertionError("real network connections are forbidden in tests")

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", blocked_sync)
    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", blocked_async)


@pytest.fixture(autouse=True)
def _inject_scripted_completion_backend(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep provider-backed tests offline through the production backend seam."""
    try:
        from tests.support.tui_backend import FakeInteractiveBackend, scripted_readiness
    except ModuleNotFoundError:
        return
    from zeta.tui import app as tui_app
    from zeta.tui import bootstrap

    def build_backend(provider: str, model: str | None, **_kwargs: object):
        selected = (
            model
            or {
                "claude": "claude-sonnet-4-6",
                "codex": "gpt-5.6-luna",
                "ollama": "qwen3:4b",
            }[provider]
        )
        return FakeInteractiveBackend(delay=0, model=selected), selected

    monkeypatch.setattr(tui_app, "build_backend", build_backend)
    monkeypatch.setattr(bootstrap, "check", scripted_readiness)


_STORE_HOME_MARKERS = (
    "storage-format.json",
    ".storage-format.lock",
    ".storage-format-shape-locks",
)


@pytest.fixture(autouse=True, scope="session")
def system_temp_root_is_not_a_zeta_home() -> Generator[None, None, None]:
    """Fail when a store treats the run's temp root as its zeta home.

    ConversationStore(dir) uses dir.parent as the home, so a store in a bare
    TemporaryDirectory() writes the home's format files into the shared temp
    root, where a later run on another WRITER_EPOCH refuses them.
    """
    import tempfile

    root = Path(tempfile.gettempdir())
    before = {name for name in _STORE_HOME_MARKERS if (root / name).exists()}
    yield
    added = sorted(
        name
        for name in _STORE_HOME_MARKERS
        if name not in before and (root / name).exists()
    )
    assert not added, (
        f"a test used the temp root {root} as a zeta home and wrote {added}; "
        "put the store under its own home, e.g. Path(d) / 'home' / 'sessions'"
    )
