"""Start an exact reserved resident through the normal foreground CLI."""

from __future__ import annotations

import os
import socket
import subprocess
from pathlib import Path
from threading import Thread

from ..authority import wire
from ..core.session import read_session_metadata_locked
from ..core.session_execution import OwnerHint, SessionExecutionLease
from ..core.session_files import session_directory
from ..tools._shared._external_identity import identity
from .adapter import ProcessProof, StartTicket
from .bootstrap import offer
from .policy import Headless, NodeConfig
from .reservation import SpawnReservation
from .state import State


def start_resident(reservation: SpawnReservation, config: NodeConfig) -> ProcessProof:
    """Commit the proof before giving the child its sole execution capability.

    A committed proof is not readiness. On failure the caller reconciles the
    reserved generation; this function does not signal an unproved process.
    """
    row = reservation.snapshot()
    launcher = config.launchers.get(row["launcher_id"])
    wire.require(config.device_id == reservation.device and config.digest == row["config_digest"]
                 and launcher is not None and isinstance(launcher.adapter, Headless)
                 and row["adapter"] == "headless", "launcher_unavailable")
    executable = launcher.adapter.zeta_executable
    wire.require(executable.is_absolute() and executable.is_file() and os.access(executable, os.X_OK),
                 "launcher_unavailable")
    session, project = row["session_id"], row["project_id"]
    sessions = reservation.home / "sessions"
    with session_directory(sessions, session, lifetime=True) as (_, directory):
        lease = SessionExecutionLease.acquire(directory, session_id=session, owner=OwnerHint("headless"),
                                              require_unowned=True, home=reservation.home)
        try:
            # A concurrent start or lifecycle control can win before we got the lease.
            current = reservation.snapshot()
            life = current["lifecycle"]
            wire.require(life["state"] in {State.SESSION_READY, State.STARTING}
                         and current["process"] is None, "effect_conflict")
            metadata = read_session_metadata_locked(sessions, session)
            wire.require(metadata.parent_session_id is None and metadata.project_id == project
                         and metadata.relay_address == row["relay_address"]
                         and not metadata.relay_assignment_senders, "session_conflict")
            if life["state"] == State.SESSION_READY:
                starting = reservation.advance(life["revision"], State.STARTING,
                                               max_active=config.max_active_launches)
                generation = starting.generation
            else:
                generation = life["generation"]
            ticket = StartTicket(reservation.operation_digest, generation)
            return _start(reservation, executable, Path(metadata.cwd), session, project, ticket, lease)
        finally:
            lease.close()


def _start(reservation, executable, cwd, session, project, ticket, lease):
    parent, inherited = socket.socketpair()
    with parent, inherited:
        locator = f"{inherited.fileno()}:{reservation.device}:{ticket.operation_digest}:{ticket.generation}"
        process = subprocess.Popen(
            (str(executable), "resident", "run", "--session", session, "--project", project,
             "--launcher-handoff", locator),
            cwd=cwd, env={"ZETA_HOME": str(reservation.home), "PATH": os.defpath},
            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            start_new_session=True, close_fds=True, pass_fds=(inherited.fileno(),),
        )
        inherited.close()
        try:
            observed = identity(process.pid)
            if observed is None or observed.zombie or observed.parent != os.getpid():
                raise OSError("launcher could not prove the child process")
            proof = ProcessProof(process.pid, ":".join(map(str, observed.birth)), lease.epoch, ticket.generation)
            offer(parent, lease, sessions=reservation.home / "sessions", session_id=session,
                  owner=OwnerHint("headless", process.pid), generation=ticket.generation,
                  birth=observed.birth, commit=lambda _: reservation.commit(ticket, proof), inherited=True)
            return proof
        finally:
            # Keep no second state owner; only reap the OS child if this parent survives.
            Thread(target=process.wait, name="zeta-resident-reaper", daemon=True).start()
