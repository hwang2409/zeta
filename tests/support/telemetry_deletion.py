"""Exercise deletion with telemetry unavailable without launching a collector."""

import sqlite3
import sys
import time
from contextlib import ExitStack, closing, contextmanager

from zeta.session_incarnation import current_owner
from zeta.telemetry import Telemetry
from zeta.telemetry.receiver import autostart, content, reader, store
from zeta.telemetry.receiver.paths import database_path

STATES = ("off", "external", "missing-otel", "stopped", "busy", "failed-launch")


@contextmanager
def deletion_environment(home, state, monkeypatch):
    """Change availability after any enclosing serve process has started."""
    endpoint = "http://127.0.0.1:4318/v1/traces" if state == "external" else autostart.OTLP_URL
    settings = home / "settings.toml"
    configured = "" if state == "off" else endpoint
    settings.write_text(f'[otel]\nendpoint = "{configured}"\n')
    path = database_path(home)
    path.parent.mkdir(exist_ok=True)
    store.open_database(path)
    unexpected = []

    def forbidden(*args, **kwargs):
        unexpected.append(True)
        raise AssertionError("deletion reached optional telemetry")

    def fail_launch(*args, **kwargs):
        raise OSError("receiver process cannot start")

    with monkeypatch.context() as patch, ExitStack() as stack:
        if state == "missing-otel":
            patch.setitem(sys.modules, "opentelemetry.sdk.resources", None)
        if state == "busy":
            connection = stack.enter_context(closing(sqlite3.connect(path)))
            connection.execute("BEGIN IMMEDIATE")
        if state == "failed-launch":
            # test-contract: seam simulate an OS process creation failure without a subprocess
            patch.setattr(autostart, "_launch", fail_launch)
            # test-contract: seam run one real launch attempt without starting the retry loop
            assert autostart.ReceiverSupervisor(home, "test-home")._launch_once() is autostart._Launch.FAILED
        # test-contract: seam trap even an accidental launch that is caught by deletion code
        patch.setattr(autostart, "_launch", forbidden)
        patch.setattr(Telemetry, "configure", forbidden)
        patch.setattr(autostart, "supervisor_for", forbidden)
        patch.setattr(store.Writer, "start", forbidden)
        # test-contract: seam trap optional receiver database access at its connection factory
        patch.setattr(store, "_connect", forbidden)
        yield
    assert not unexpected


def seed_observation(home, sid):
    owner = current_owner(home, sid)
    assert owner is not None
    path = database_path(home)
    path.parent.mkdir(exist_ok=True)
    store.open_database(path)
    with closing(sqlite3.connect(path)) as connection:
        connection.execute("PRAGMA foreign_keys=ON")
        content.insert(connection, home, content.Observation(owner, "root", "tool", 0, "root"), time.time_ns())
        content.insert(connection, home, content.Observation(owner, "child", "acp", 0, "child"), time.time_ns())
    return owner


def assert_observations(home, owner, *, deleted):
    expected = (("deleted", None),) * 2 if deleted else (("available", "root"), ("available", "child"))
    assert (
        reader.observation_content(home, owner, "root", "tool", 0),
        reader.observation_content(home, owner, "child", "acp", 0),
    ) == expected
    # The reader must hide data without relying on physical cleanup (no receiver running).
    with closing(sqlite3.connect(database_path(home))) as connection:
        assert connection.execute(
            "SELECT count(*) FROM content_observations WHERE source_incarnation_id=?",
            (owner.source_incarnation_id,),
        ).fetchone() == (2,)
