"""Idempotent child-run spawn coordinator layered over ChildSpawnOperation and worktrees."""

from __future__ import annotations

import asyncio
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

from ...core.agent_progress import publish_child_started
from ...core.agent_state import (
    BrokenAgentLifecycle,
    LoadedAgentLifecycle,
    MissingAgentLifecycle,
    read_agent_lifecycle_state,
)
from ...core.checkpoints import _now
from ...core.child_spawn_operation import (
    ChildSpawnOperation,
    ChildSpawnOperationBusyError,
    ChildSpawnOperationCapacityError,
    ChildSpawnOperationConflictError,
    ChildSpawnOperationError,
    ChildSpawnOperationIdentity,
    ChildSpawnOperationInvalidError,
    ChildSpawnOperationRecord,
    ChildSpawnOperationStateUnavailableError,
    OperationFailureCode,
    ParentGeneration,
)
from ...core.session_files import child_directory
from ...runtime.offload import await_joined_offload
from ...tools._shared.cwd_state import require_bash_cwd
from ...worktrees import Refused, WorktreeRecoveryError
from ...worktrees import child as child_worktree
from ..child_run_owner import ChildControlError

if TYPE_CHECKING:
    from ...core.store import ConversationStore
    from ...runtime.loop import AgentLoop


@dataclass(frozen=True, slots=True)
class SpawnChildOutcome:
    """Result of one serve child_run_spawn request."""

    run_id: str
    duplicate: bool | None = None
    worktree: dict[str, str] | None = None


def public_reply_worktree(record: Mapping[str, Any] | None) -> dict[str, str] | None:
    """Project `{path, branch, base, base_sha}` for the direct `child_run_spawn` reply."""
    if not isinstance(record, Mapping):
        return None
    path = record.get("path")
    branch = record.get("branch")
    base = record.get("base")
    base_sha = record.get("base_sha")
    if (
        type(path) is str
        and path
        and type(branch) is str
        and branch
        and type(base) is str
        and base
        and type(base_sha) is str
        and base_sha
    ):
        return {"path": path, "branch": branch, "base": base, "base_sha": base_sha}
    return None


def _record_reply_worktree(record: ChildSpawnOperationRecord) -> dict[str, str] | None:
    if record.worktree is None:
        return None
    return {
        "path": record.worktree.path,
        "branch": record.worktree.branch,
        "base": record.worktree.base,
        "base_sha": record.worktree.base_sha,
    }


def _read_durable_child_lifecycle(
    directory_fd: int, session_dir: Any, child_index: int
) -> object:
    """Inspect a reserved child's agent_lifecycle.json off-loop without touching resident store state."""
    child_path = session_dir / "agents" / str(child_index)
    lifecycle_path = child_path / "agent_lifecycle.json"
    try:
        with (
            child_directory(directory_fd, "agents") as agents_fd,
            child_directory(agents_fd, str(child_index)) as child_fd,
        ):
            return read_agent_lifecycle_state(child_fd, lifecycle_path)
    except FileNotFoundError:
        return MissingAgentLifecycle(lifecycle_path)
    except OSError:
        return BrokenAgentLifecycle(
            lifecycle_path, "reserved child directory is unreadable or unsafe"
        )


def _has_child_run_started_row(parent_store: ConversationStore, run_id: str) -> bool:
    return any(
        ref.type == "child_run_started" and ref.facts == (run_id,)
        for ref in parent_store.resident_refs()
    )


def _lifecycle_matches_record(
    lifecycle: Mapping[str, Any], record: ChildSpawnOperationRecord
) -> bool:
    if lifecycle.get("handle") != record.run_id:
        return False
    wt = lifecycle.get("worktree")
    if record.variant == "ordinary":
        return wt is None
    if record.worktree is None or type(wt) is not dict:
        return False
    return (
        wt.get("name") == record.worktree.name
        and wt.get("path") == record.worktree.path
        and wt.get("branch") == record.worktree.branch
        and wt.get("base") == record.worktree.base
        and wt.get("base_sha") == record.worktree.base_sha
    )


def _map_operation_error(exc: ChildSpawnOperationError) -> ChildControlError:
    if isinstance(exc, ChildSpawnOperationBusyError):
        return ChildControlError("operation_busy")
    if isinstance(exc, ChildSpawnOperationConflictError):
        return ChildControlError("child_run_spawn_operation_conflict")
    if isinstance(exc, ChildSpawnOperationCapacityError):
        return ChildControlError("child_run_spawn_operation_capacity")
    return ChildControlError("state_unavailable")


def _is_worktree_lock_busy(exc: Refused) -> bool:
    return "another prepare or cleanup of " in str(exc)


async def _transition_or_close(
    op: ChildSpawnOperation,
    expected_state: Literal["admitted", "reserved", "worktree_ready"],
    new_state: Literal["worktree_ready", "complete", "failed", "unavailable"],
    *,
    failure_code: OperationFailureCode | None = None,
) -> ChildSpawnOperationRecord:
    try:
        return await op.transition_async(
            expected_state, new_state, failure_code=failure_code
        )
    except ChildSpawnOperationError as exc:
        raise _map_operation_error(exc) from None


class IdempotentSpawnSession:
    """Holds one exclusive ChildSpawnOperation owner across child setup and recovery."""

    def __init__(
        self,
        *,
        op: ChildSpawnOperation,
        identity: ChildSpawnOperationIdentity,
        record: ChildSpawnOperationRecord | None,
    ) -> None:
        self.op = op
        self.identity = identity
        self.record = record
        self._completed = False

    @property
    def is_reserved(self) -> bool:
        return self.record is not None and self.record.state in {
            "reserved",
            "worktree_ready",
        }

    @property
    def completed(self) -> bool:
        return self._completed

    @property
    def reply_worktree(self) -> dict[str, str] | None:
        return None if self.record is None else _record_reply_worktree(self.record)

    @classmethod
    async def begin(
        cls,
        loop: AgentLoop,
        *,
        operation_id: str,
        wire_params: Mapping[str, object],
    ) -> IdempotentSpawnSession | SpawnChildOutcome:
        """Acquire exclusive ownership, classify durable state, and reconcile completed runs."""
        try:
            identity = ChildSpawnOperationIdentity.from_wire(operation_id, wire_params)
        except ValueError:
            raise ChildControlError("invalid_params") from None
        try:
            parent_gen = await await_joined_offload(
                ParentGeneration.from_store, loop.store
            )
            op = await ChildSpawnOperation.acquire_async(
                parent_gen, identity.operation_digest
            )
        except ChildSpawnOperationError as exc:
            raise _map_operation_error(exc) from None

        try:
            existing = await op.read_record_async()
        except ChildSpawnOperationError as exc:
            await op.close_async()
            raise _map_operation_error(exc) from None

        if existing is None or existing.state == "admitted":
            if existing is not None and (
                existing.request_identity_digest != identity.request_identity_digest
                or existing.variant != identity.variant
            ):
                await op.close_async()
                raise ChildControlError("child_run_spawn_operation_conflict")
            return cls(op=op, identity=identity, record=existing)

        try:
            if (
                existing.request_identity_digest != identity.request_identity_digest
                or existing.variant != identity.variant
            ):
                raise ChildControlError("child_run_spawn_operation_conflict")

            if existing.state == "failed":
                raise ChildControlError("state_unavailable")
            if existing.state == "unavailable":
                raise ChildControlError("state_unavailable")

            assert existing.run_id is not None and existing.child_index is not None
            has_start_row = _has_child_run_started_row(loop.store, existing.run_id)
            lifecycle_read = await await_joined_offload(
                _read_durable_child_lifecycle,
                loop.store.directory_fd,
                loop.store.session_dir,
                existing.child_index,
            )

            if existing.state == "complete":
                if (
                    not isinstance(lifecycle_read, LoadedAgentLifecycle)
                    or not _lifecycle_matches_record(lifecycle_read.value, existing)
                    or not has_start_row
                ):
                    raise ChildControlError("state_unavailable")
                assert existing.run_id is not None
                await op.close_async()
                return SpawnChildOutcome(
                    run_id=existing.run_id,
                    duplicate=True,
                    worktree=_record_reply_worktree(existing),
                )

            # existing.state is "reserved" or "worktree_ready"
            if isinstance(lifecycle_read, BrokenAgentLifecycle):
                await _transition_or_close(
                    op, existing.state, "unavailable", failure_code="child_state_mismatch"
                )
                raise ChildControlError("state_unavailable")

            if isinstance(lifecycle_read, LoadedAgentLifecycle):
                lifecycle = lifecycle_read.value
                if not _lifecycle_matches_record(lifecycle, existing):
                    await _transition_or_close(
                        op, existing.state, "unavailable", failure_code="child_state_mismatch"
                    )
                    raise ChildControlError("state_unavailable")
                if existing.variant == "worktree" and lifecycle.get("finished_at") is None:
                    assert existing.target is not None and existing.run_id is not None
                    try:
                        await child_worktree.verify_adopted_async(
                            existing.target,
                            existing.run_id,
                            require_head_at_base=False,
                        )
                    except WorktreeRecoveryError as exc:
                        await _transition_or_close(
                            op, existing.state, "unavailable", failure_code=exc.reason_code  # type: ignore[arg-type]
                        )
                        raise ChildControlError("state_unavailable") from None
                    except Refused as exc:
                        if _is_worktree_lock_busy(exc):
                            raise ChildControlError("operation_busy") from None
                        await _transition_or_close(
                            op, existing.state, "unavailable", failure_code="worktree_mismatch"
                        )
                        raise ChildControlError("state_unavailable") from None
                    except OSError:
                        await _transition_or_close(
                            op, existing.state, "unavailable", failure_code="repository_unavailable"
                        )
                        raise ChildControlError("state_unavailable") from None

                if existing.variant == "worktree" and existing.state == "reserved":
                    existing = await _transition_or_close(op, "reserved", "worktree_ready")

                assert existing.run_id is not None
                appended_entry = None
                if not has_start_row:
                    parent_identity = loop.agent_instance_id or loop.store.session_id
                    agent_type = lifecycle.get("agent_type")
                    stored_agent_type = None if agent_type == "general" else agent_type
                    appended_entry = await loop.store.append_child_run_started_async(
                        existing.run_id,
                        parent_identity if loop.agent_instance_id is not None else None,
                        stored_agent_type if type(stored_agent_type) is str else None,
                        str(lifecycle.get("description") or ""),
                        str(lifecycle.get("started_at") or _now()),
                    )

                await _transition_or_close(op, existing.state, "complete")
                await op.close_async()
                if appended_entry is not None:
                    marker = loop.store.agent_children().get(existing.run_id) or {}
                    publish_child_started(
                        existing.run_id,
                        appended_entry.seq,
                        appended_entry.data,
                        lifecycle=lifecycle,
                        accepts_follow_ups=marker.get("accepts_follow_ups") is True,
                    )
                return SpawnChildOutcome(
                    run_id=existing.run_id,
                    duplicate=False,
                    worktree=_record_reply_worktree(existing),
                )

            # MissingAgentLifecycle
            if has_start_row:
                await _transition_or_close(
                    op, existing.state, "unavailable", failure_code="child_state_mismatch"
                )
                raise ChildControlError("state_unavailable")

            return cls(op=op, identity=identity, record=existing)
        except BaseException:
            if op.is_open:
                await op.close_async()
            raise

    async def reserve_and_prepare(
        self,
        loop: AgentLoop,
        directory: child_worktree.ChildDirectory,
        *,
        parent_identity: str,
    ) -> tuple[int, str]:
        """Admit (if needed), reserve child index/run, and create/adopt worktree."""
        if self.record is None:
            try:
                self.record, _ = await self.op.admit_or_read_async(self.identity)
            except ChildSpawnOperationError as exc:
                raise _map_operation_error(exc) from None

        if self.record.state == "admitted":
            target = None
            if self.record.variant == "worktree":
                assert directory.request is not None
                try:
                    repo_cwd = (
                        require_bash_cwd(loop.tool_registry.bash_cwd)
                        if directory.request.repository is None
                        else None
                    )
                    target = await child_worktree.resolve_target_async(
                        directory.request, repo_cwd
                    )
                except WorktreeRecoveryError:
                    raise ChildControlError("state_unavailable") from None
                except ChildSpawnOperationError as exc:
                    raise _map_operation_error(exc) from None
                except (Refused, OSError, ValueError, RuntimeError):
                    raise ChildControlError("invalid_params") from None
            try:
                self.record = await self.op.reserve_with_parent_store_async(
                    loop.store, parent_identity=parent_identity, target=target
                )
            except ChildSpawnOperationInvalidError:
                raise ChildControlError("invalid_params") from None
            except ChildSpawnOperationError as exc:
                raise _map_operation_error(exc) from None
        else:
            try:
                await self.op.ensure_reserved_child_directory_async(
                    loop.store, self.record
                )
            except ChildSpawnOperationStateUnavailableError:
                await self.mark_unavailable("child_state_mismatch")
                raise ChildControlError("state_unavailable") from None
            except ChildSpawnOperationError as exc:
                raise _map_operation_error(exc) from None

        assert self.record.child_index is not None and self.record.run_id is not None

        if self.record.variant == "worktree":
            assert self.record.target is not None
            if self.record.state == "worktree_ready":
                try:
                    await child_worktree.verify_adopted_async(
                        self.record.target,
                        self.record.run_id,
                        require_head_at_base=True,
                    )
                except WorktreeRecoveryError as exc:
                    await self.mark_unavailable(exc.reason_code)  # type: ignore[arg-type]
                    raise ChildControlError("state_unavailable") from None
                except Refused as exc:
                    if _is_worktree_lock_busy(exc):
                        raise ChildControlError("operation_busy") from None
                    await self.mark_unavailable("worktree_mismatch")
                    raise ChildControlError("state_unavailable") from None
                except OSError:
                    await self.mark_unavailable("repository_unavailable")
                    raise ChildControlError("state_unavailable") from None
                reserved_wt = child_worktree.ReservedWorktree(
                    outcome="adopted_with_receipt",
                    target=self.record.target,
                    owner=self.record.run_id,
                    record={
                        "name": self.record.target.name,
                        "path": self.record.target.path,
                        "branch": self.record.target.branch,
                        "base": self.record.target.base,
                        "base_sha": self.record.target.base_sha,
                    },
                )
                directory.adopt(reserved_wt)
            else:
                try:
                    reserved_wt = await child_worktree.reserve_or_recover_async(
                        self.record.target,
                        self.record.run_id,
                        require_head_at_base=True,
                    )
                except WorktreeRecoveryError as exc:
                    await self.mark_unavailable(exc.reason_code)  # type: ignore[arg-type]
                    raise ChildControlError("state_unavailable") from None
                except Refused as exc:
                    if _is_worktree_lock_busy(exc):
                        raise ChildControlError("operation_busy") from None
                    await self.mark_failed("setup_failed")
                    raise ChildControlError("state_unavailable") from None
                except (OSError, ValueError):
                    await self.mark_failed("setup_failed")
                    raise ChildControlError("state_unavailable") from None

                directory.adopt(reserved_wt)
                try:
                    self.record = await self.op.transition_async(
                        "reserved", "worktree_ready"
                    )
                except ChildSpawnOperationError as exc:
                    raise _map_operation_error(exc) from None

        return self.record.child_index, self.record.run_id

    async def complete_and_close(self) -> None:
        """Atomically publish durable complete and release the operation owner."""
        if self._completed:
            return
        assert self.record is not None and self.record.state in {
            "reserved",
            "worktree_ready",
        }
        try:
            self.record = await self.op.transition_async(self.record.state, "complete")
        except ChildSpawnOperationError as exc:
            raise _map_operation_error(exc) from None
        self._completed = True
        await self.op.close_async()

    async def _adopt_existing_for_discard(
        self, directory: child_worktree.ChildDirectory | None
    ) -> None:
        """Adopt an already-created receipted worktree without ever creating a new one."""
        if (
            directory is None
            or directory._pending
            or not self.op.is_open
            or self.record is None
            or self.record.variant != "worktree"
            or self.record.state not in {"reserved", "worktree_ready"}
            or self.record.target is None
            or self.record.run_id is None
        ):
            return
        try:
            await child_worktree.verify_adopted_async(
                self.record.target,
                self.record.run_id,
                require_head_at_base=True,
            )
        except (WorktreeRecoveryError, Refused, OSError, ValueError):
            return
        directory.adopt(
            child_worktree.ReservedWorktree(
                outcome="adopted_with_receipt",
                target=self.record.target,
                owner=self.record.run_id,
                record={
                    "name": self.record.target.name,
                    "path": self.record.target.path,
                    "branch": self.record.target.branch,
                    "base": self.record.target.base,
                    "base_sha": self.record.target.base_sha,
                },
            )
        )

    async def reconcile_cancel(
        self, directory: child_worktree.ChildDirectory
    ) -> None:
        """Reconcile a joined cancellation before child start and publish terminal failed."""
        if self.op.is_open:
            try:
                self.record = await self.op.read_record_async()
            except ChildSpawnOperationError:
                pass
        if self.record is not None and self.record.state == "complete":
            self._completed = True
            await self.close()
            return
        await self.mark_failed("request_canceled", directory)

    async def mark_failed(
        self,
        code: Literal["setup_failed", "request_canceled"],
        directory: child_worktree.ChildDirectory | None = None,
    ) -> None:
        """Discard any pending worktree once, publish durable failed, and close owner."""
        await self._adopt_existing_for_discard(directory)
        if directory is not None:
            await directory.discard()
        if (
            self.op.is_open
            and self.record is not None
            and self.record.state in {"reserved", "worktree_ready"}
        ):
            try:
                self.record = await self.op.transition_async(
                    self.record.state, "failed", failure_code=code
                )
            except ChildSpawnOperationError:
                pass
        await self.close()

    async def mark_unavailable(self, code: OperationFailureCode) -> None:
        """Publish durable unavailable without touching or deleting evidence."""
        if (
            self.op.is_open
            and self.record is not None
            and self.record.state in {"reserved", "worktree_ready"}
        ):
            try:
                self.record = await self.op.transition_async(
                    self.record.state, "unavailable", failure_code=code
                )
            except ChildSpawnOperationError:
                pass
        await self.close()

    async def close(self) -> None:
        if self.op.is_open:
            await self.op.close_async()


async def run_shielded(coro: Any) -> None:
    """Finish a short cleanup/transition coroutine even if the caller is canceled."""
    from ..background_lifecycle import _complete_despite_cancellation

    task = asyncio.create_task(coro)
    await _complete_despite_cancellation(task)
