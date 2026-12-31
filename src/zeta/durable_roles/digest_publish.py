"""Local display cache of committed lanes; never consumed as role state."""

from __future__ import annotations

import os
from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager, nullcontext

from .._unix_permissions import _leaf_refusal
from ..core.session_files import (
    SessionError,
    SessionFileTooLarge,
    child_directory,
    read_session_file,
    require_off_loop_lock,
    stage_session_file,
    unlink_session_file,
)
from ..project_errors import ProjectRegistryError
from ..project_registry import ProjectRegistry
from ..project_schema import validate_project_id
from ..storage_format import StorageFeature, feature_enabled
from . import _DOMAIN, _identity, _private_file, _read_document
from ._validation import RoleConflict, RoleError, check_id
from .lanes import MAX_DIGEST_BYTES, LaneDigest, LaneState, project_digest
from .records import RoleRecord

# project, lane, current owning role and root (both None for retirement).
DigestPermit = Callable[[str, str, str | None, str | None], bool]


class LaneDigestUnavailable(RoleError):
    """The generated copy is unavailable; says nothing about mutation success."""


def _find_lane(roles: dict[str, RoleRecord], lane_id: str) -> tuple[RoleRecord, LaneState] | None:
    # Decoding the canonical document has already enforced a single owner.
    for role in roles.values():
        for lane in role.lanes:
            if lane.lane_id == lane_id:
                return role, lane
    return None


@contextmanager
def _directory(home_fd: int, project_id: str, *, create: bool) -> Iterator[int | None]:
    with ExitStack() as stack:
        directory = home_fd
        if _leaf_refusal(directory, os.fstat(directory)) is not None:
            raise LaneDigestUnavailable("unsafe digest home")
        for name in ("scratch", "lanes", "generated", project_id):
            try:
                child = stack.enter_context(child_directory(directory, name, create=create))
            except FileNotFoundError:
                if create:
                    raise
                yield None
                return
            if _leaf_refusal(child, os.fstat(child)) is not None:
                raise LaneDigestUnavailable("unsafe digest directory")
            if create:
                # Persist the directory chain, including any earlier interrupted creation.
                os.fsync(directory)
            directory = child
        yield directory


def _check_file(info: os.stat_result) -> None:
    try:
        _private_file(info)
    except RoleError:
        raise LaneDigestUnavailable("unsafe digest file") from None


def _matches(directory: int, name: str, data: bytes) -> bool:
    try:
        return read_session_file(directory, name, limit=MAX_DIGEST_BYTES, check=_check_file) == data
    except (FileNotFoundError, SessionFileTooLarge):
        return False


def refresh_lane_digest(
    registry: ProjectRegistry, project_id: str, lane_id: str, *, permit: DigestPermit,
) -> LaneDigest | None:
    """Refresh or retire one local digest without mutating the role document.

    Call off-loop, separately from the state commit. The trusted adapter binds
    the permit to the local audience and exact refresh action (including explicit
    authority to retire an absent lane). No permit is derived from the file.
    Return the structured projection, or None for an authorized absent lane.
    RoleConflict means the snapshot changed during refresh: discard and retry
    from current state. LaneDigestUnavailable means the projection failed, not
    that the committed lane operation failed.
    """
    require_off_loop_lock("lane digest refresh", LaneDigestUnavailable)
    validate_project_id(project_id)
    check_id(lane_id)
    writer = registry._storage_lease
    if not feature_enabled(writer.observed_epoch, StorageFeature.PROJECT_LOCKS):
        raise LaneDigestUnavailable("lane digests require named project locks")
    try:
        with registry._project_lock(project_id, _DOMAIN, exclusive=False) as fd:
            identity = _identity(os.fstat(fd))
            snapshot = _find_lane(_read_document(fd, project_id), lane_id)
        owner = snapshot[0] if snapshot is not None else None
        role_id = owner.role_id if owner is not None else None
        root = owner.current_root if owner is not None else None

        def check_permit() -> None:
            if permit(project_id, lane_id, role_id, root) is not True:
                raise RoleError("lane digest access denied")

        check_permit()

        digest = None
        if snapshot is not None:
            owner, lane = snapshot
            # The receipt pins a worktree identity, not its moving git HEAD.
            digest = project_digest(
                lane, project_id=project_id, role_revision=owner.revision, head=None, owner_name=owner.name,
            )
        name = f"{lane_id}.md"
        data = digest.markdown().encode("utf-8") if digest is not None else None
        with _directory(writer.directory_fd, project_id, create=data is not None) as directory:
            staged = (stage_session_file(directory, name, data)
                      if directory is not None and data is not None else nullcontext())
            with staged as publish, registry._project_lock(project_id, _DOMAIN, exclusive=True) as fd:
                check_permit()
                if (
                    _identity(os.fstat(fd)) != identity
                    or _find_lane(_read_document(fd, project_id), lane_id) != snapshot
                ):
                    raise RoleConflict("lane changed during digest refresh")
                # Finish durability of an un-synced role document replace before
                # publishing, retiring, or returning a projection for it.
                os.fsync(fd)
                if directory is not None:
                    if data is None:
                        # Unlink only this dir-relative cache entry; never follow it.
                        # Also finish a prior unlink whose directory fsync failed.
                        unlink_session_file(directory, name, sync_missing=True)
                    elif _matches(directory, name, data):
                        # Also finish a prior replace whose directory fsync failed.
                        os.fsync(directory)
                    else:
                        assert publish is not None
                        publish()
        return digest
    except (OSError, SessionError, ProjectRegistryError):
        raise LaneDigestUnavailable("lane digest unavailable") from None
