from __future__ import annotations

import ast
from pathlib import Path

# Direct durability callbacks are permitted only behind a gated writer, for
# immutable payloads, or for an intrinsic append format.
_DURABILITY_CALLBACKS = {
    ("core/session.py", "create", "atomic_publish_file"),  # private operation staging
    ("core/session_operation/transaction.py", "finalize", "atomic_publish_file"),  # under stripe and generation pin, gated for v1/v2
    ("core/child_spawn_operation/__init__.py", "_publish_aggregate_locked", "atomic_publish_file"),  # under operation owner + aggregate flock, epoch 21 gated
    # Both ledger versions publish through this root-scoped, epoch-gated flock.
    ("core/session_tree_budget/__init__.py", "_publish", "atomic_publish_file"),
    ("core/session_tree_budget/_receipts.py", "publish_receipt", "atomic_publish_file"),
    ("core/transcript_recovery/__init__.py", "_abandon_recovery", "write_json_file"),
    ("core/transcript_recovery/__init__.py", "reconcile_pending", "write_json_file"),
    ("core/transcript_recovery/__init__.py", "repair_transcript", "write_json_file"),
    (
        "core/transcript_recovery/__init__.py",
        "set_memory_review_required",
        "write_json_file",
    ),
    ("core/transcript_recovery/__init__.py", "resume_memory_review", "write_json_file"),
    ("session_retention/pin.py", "write_retention_pin", "atomic_publish_file"),
    ("session_retention/__init__.py", "publish", "atomic_publish_file"),
    ("session_retention/__init__.py", "_publish_arm", "atomic_publish_file"),
    ("session_retention/__init__.py", "_store_state", "atomic_publish_file"),
    ("session_retention/transaction.py", "_publish", "atomic_publish_file"),
    ("project_registry.py", "_publish", "atomic_publish_file"),
    ("project_registry.py", "publish", "atomic_publish_file"),
    ("project_registry.py", "_backup_session_records", "write_session_file_if_absent"),
    ("project_inbox.py", "_publish_once", "write_session_file_if_absent"),
    ("core/agent_state.py", "ensure_turn_limit_handoff", "write_session_file_if_absent"),
    ("skills/resource_store.py", "write", "write_session_file_if_absent"),
    ("config/home_instruction.py", "write", "write_session_file_if_absent"),
    ("config/home_instruction.py", "read_or_seed_for_composition", "write_session_file_if_absent"),
    ("project_inbox_sent/__init__.py", "publish", "atomic_publish_file"),
    ("project_inbox_sent/__init__.py", "_write_spill", "atomic_publish_file"),
    ("project_inbox.py", "_publish_record", "atomic_publish_file"),
    ("project_inbox.py", "_set_delegation", "atomic_publish_file"),
    ("project_inbox_sent/generation.py", "advance", "atomic_publish_file"),
    (
        "memory/entry_history.py",
        "_rollback_memory_migration_for_test",
        "atomic_publish_file",
    ),
    ("memory/version_store.py", "_publish_payloads", "atomic_publish_file"),
    ("memory/version_store.py", "_publish_legacy_json", "atomic_publish_file"),
    ("remote_sync/project_publish.py", "publish_version", "atomic_publish_file"),
    ("remote_sync/project_publish.py", "_publish_payloads", "atomic_publish_file"),
    ("remote_sync/project_publish.py", "_publish_side_files", "atomic_publish_file"),
    ("runtime/loop/persistence.py", "_persist", "write_json_file"),
    # Derived-index side file, rebuildable like the index it sits beside.
    ("transcript_search/index.py", "_write_dirty", "write_json_file"),
    # Role records: under the project role-domain lock and the role's own flock, project-locks gated.
    ("durable_roles/__init__.py", "_publish", "atomic_publish_file"),
    # Watch ledger, cadence, and reference index: each under its domain_authority lock, child-park gated.
    ("watch/ledger.py", "save", "atomic_publish_file"),
    ("watch/polling.py", "save", "atomic_publish_file"),
    ("watch/references.py", "_write", "atomic_publish_file"),
}

# Raw replace/rename sites are classified so a newly named direct writer cannot
# evade the inventory. These are durability primitives, gated state moves, or
# authoritative paths owned by another accepted slice.
_RAW_PUBLICATION = {
    # Verified backup publication in the sibling repository, under both fences.
    ("upgrade/_backup.py", "_publish_backup", "os.rename"),
    # Private upgrade receipts under run/upgrade, fsynced and renamed in one directory fd.
    ("upgrade/_receipt.py", "_write", "os.rename"),
    # Sanitized replacement only, under exclusive home maintenance and session leases.
    ("core/store/session_scrub.py", "_rewrite", "os.replace"),
    ("session_incarnation/__init__.py", "_create", "os.replace"),
    ("storage_format.py", "_publish_manifest", "os.replace"),
    ("project_registry.py", "_rename_without_replacement", "os.rename"),
    ("session_retention/transaction.py", "_move_to_trash", "os.rename"),
    ("project_inbox.py", "claim", "os.rename"),
    ("project_inbox.py", "done_with_outcome", "os.rename"),
    # Batched resident-reply state moves: fsync each replacement file and the
    # source directory before renames, then fsync the destination before the
    # source directory again to persist removals.
    ("project_inbox.py", "_publish_and_move", "os.rename"),
    ("project_inbox.py", "_recover_stale", "os.rename"),
    ("project_memory_history.py", "_publish_mirror_file", "os.replace"),
    ("tools/_spill.py", "_publish_staged", "os.replace"),
    # worktree receipts live in the repository's git dir, not the zeta home.
    ("worktrees/__init__.py", "_write_receipt_atomic", "os.replace"),
    ("core/session.py", "_publish_created_session", "os.replace"),
    ("core/session_links.py", "_quarantine_entry", "os.rename"),
    # write_session_file and stage_session_file publish through the staged file's publish callback.
    ("core/session_files.py", "publish", "os.replace"),
    ("core/session_files.py", "bump_generation", "os.replace"),
    # disposable derived sidecar: a rebuild installs its staged copy whole
    ("core/store/_history_index.py", "_rebuild", "os.replace"),
    # immutable model cache: published only after its pinned sha256 matches
    ("voice/whisper_cpp.py", "download_model", "os.replace"),
    # Rebuildable model metadata cache, not stored session state.
    ("providers/openai_catalog.py", "_write_cache", "os.replace"),
    ("core/transcript_recovery/__init__.py", "repair_transcript", "os.replace"),
    ("memory/reconciliation_state.py", "_write_receipt_archive", "os.replace"),
    ("memory/reconciliation_state.py", "_publish_bytes", "os.replace"),
    ("memory/auto.py", "_append_diagnostic_record", "os.replace"),
    ("server/transport.py", "write_connection_file", "os.replace"),
    # Hash-only web-device file, under its leaf flock and the home's WEB_DEVICES epoch gate.
    ("web_devices/__init__.py", "_publish", "os.replace"),
    # Redacted transient process status, visible only under the active lease.
    ("subscription_proxy/status.py", "_publish", "os.replace"),
    # Lease-checked diagnostic projection, not authoritative session or budget state.
    ("resident/health.py", "write_resident_health", "os.replace"),
    # Ephemeral lease-checked fleet presence and per-home random machine ID, not stored session/project format.
    ("fleet/machine_identity.py", "_publish_id", "os.replace"),
    ("core/session_execution/lifetime.py", "publish", "os.replace"),
    ("remote/descriptor.py", "publish", "os.replace"),
    # Standalone enrollment secret, not session or project stored-format state.
    ("relay/credential.py", "_publish", "os.replace"),
    ("mcp/management.py", "_atomic_json", "os.replace"),
    ("mcp/oauth_store.py", "_publish_locked", "os.replace"),
    ("mcp/stderr_log.py", "_rotate", "os.replace"),
    ("tools/_atomic_replace.py", "atomic_replace", "os.replace"),
    # Batch user-file edit publish and rollback rename via dir_fd; not zeta home state.
    ("tools/_atomic_replace.py", "replace", "os.replace"),
    ("remote_sync/memory.py", "_atomic_write_file", "os.replace"),
    ("remote_sync/memory.py", "_atomic_copy_file", "os.replace"),
    ("remote_sync/__init__.py", "_rewrite_cwd", "os.replace"),
    ("remote_sync/__init__.py", "_atomic_copy_file", "os.replace"),
    ("remote_sync/__init__.py", "_write_json", "os.replace"),
    ("remote_sync/project_publish.py", "publish_local_project", "os.rename"),
    ("remote_sync/project_publish.py", "atomic_publish_file", "os.replace"),
    ("accounts/publication.py", "atomic_publish", "os.replace"),
    ("diagnostics/tui_stalls.py", "_append_bounded_record", "os.replace"),
    ("transcript_search/index.py", "_replacement_database", "os.replace"),
    ("transcript_search/index.py", "_rebuild_slice_locked", "os.replace"),
    ("attention_replies.py", "stage", "os.replace"),
    ("attention_replies.py", "_finish_journal_locked", "os.replace"),
    # a sealed reply journal that can never close moves out of recovery, kept for repair
    ("attention_replies.py", "_park_journal_locked", "os.replace"),
    ("attention_replies.py", "_prepare_locked", "os.replace"),
    # Per-process runtime marker of a producer whose captures no receiver records; lives with the process.
    ("telemetry/receiver/process.py", "_write_marker", "os.replace"),
    # The receiver lock owner publishes one per-home write budget arm or cooldown.
    ("telemetry/receiver/write_guard.py", "_write", "os.replace"),
    # Stable macOS executable alias under ZETA_HOME/run/process-name; not stored session or project data.
    ("cli/process_name.py", "_materialize_alias", "os.replace"),
    # The alias build's cached interpreter digest under the same run/process-name root.
    ("cli/process_name.py", "_source_digest", "os.replace"),
}

_RAW_DELETION = {
    ("core/store/session_scrub.py", "_rewrite", "unlink"),  # own sanitized staging file
    ("core/store/session_scrub.py", "_drop_caches", "unlink"),  # rebuildable indexes, offline
    # rebuildable history indexes of an idle store dir, under its retention lock set
    ("session_retention/index_prune.py", "_store", "unlink"),

    ("session_incarnation/__init__.py", "_create", "unlink"),
    # the temporary file of a failed upgrade receipt publication
    ("upgrade/_receipt.py", "_write", "unlink"),
    # a host's presence record when it closes, and a finished attempt's request
    ("upgrade/_receipt.py", "remove", "unlink"),
    # a removed worktree's receipt, in the repository's git dir
    ("worktrees/__init__.py", "_write_receipt_atomic", "unlink"),
    ("worktrees/__init__.py", "remove", "unlink"),
    # Private macOS executable alias staging temp and superseded build aliases; not stored session or project data.
    ("cli/process_name.py", "_materialize_alias", "unlink"),
    ("cli/process_name.py", "_cleanup_old_aliases", "unlink"),
    ("cli/process_name.py", "_source_digest", "unlink"),
    ("accounts/logout.py", "_remove_directory_files", "unlink"),
    ("accounts/publication.py", "atomic_publish", "unlink"),
    # Stale unpublished credential temps only; the canonical file is untouched.
    ("accounts/publication.py", "discard_credential_temps", "unlink"),
    # Only a new login or import removes a credential that does not parse, then publishes its own.
    ("accounts/publication.py", "discard_unparseable_credential", "unlink"),
    ("accounts/store.py", "_delete_publication_pending", "unlink"),
    ("accounts/store.py", "_unlink_legacy_file", "unlink"),
    # A finished child's dead tmux sockets in its private /private/tmp/zt-<uid>/<h10> dir; not stored data.
    ("tools/_shared/write_scope.py", "release", "unlink"),
    ("remote/descriptor.py", "remove", "unlink"),
    ("remote/descriptor.py", "_unlink_if_owned", "unlink"),
    # A host-wake socket file nobody listens on, by the identity it had when checked; not stored data.
    ("host_wake.py", "_unlink_if_owned", "unlink"),
    ("subscription_proxy/runtime.py", "_remove_descriptor", "unlink"),
    # Bounded cleanup of inactive process-status files, not stored session data.
    ("subscription_proxy/status.py", "_remove", "unlink"),
    # Failed publication cleans up only its private staging file.
    ("resident/health.py", "write_resident_health", "unlink"),
    # Removes only the unpublished temporary secret.
    ("relay/credential.py", "_publish", "unlink"),
    # Removes only the metadata cache's unpublished temporary file.
    ("providers/openai_catalog.py", "_write_cache", "unlink"),
    ("core/checkpoints/workspace.py", "_current_tree_sha", "unlink"),
    ("core/checkpoints/workspace.py", "_materialise_tree", "unlink"),
    ("core/checkpoints/workspace.py", "_prune_stale_entries", "unlink"),
    ("core/checkpoints/workspace.py", "_reserve_shadow_index_path", "unlink"),
    ("core/checkpoints/workspace.py", "_write_current_shadow_commit", "unlink"),
    ("core/checkpoints/workspace.py", "reset_corruption", "unlink"),
    ("core/project_context.py", "_load_home_identity", "unlink"),
    ("core/session.py", "_reconcile_project_link", "unlink"),
    # Removes only the unpublished generation temp after a failed write.
    ("core/session_files.py", "bump_generation", "unlink"),
    ("core/session_files.py", "copy_session_tree", "unlink"),
    ("core/session_files.py", "unlink_session_file", "unlink"),
    ("core/session_files.py", "stage_session_file", "unlink"),
    ("core/session_files.py", "write_session_file_if_absent", "unlink"),
    ("core/session_links.py", "_remove_entry", "unlink"),
    ("core/store/_history_index.py", "_remove_file", "unlink"),
    ("tui/stderr_capture.py", "_open_capture", "unlink"),
    ("tui/stderr_capture.py", "_retain_logs", "unlink"),
    ("telemetry/receiver/process.py", "_home_id", "unlink"),
    # The transient receiver-startup progress mark, removed by the writer that made it.
    ("telemetry/receiver/paths.py", "close", "unlink"),
    # The receiver lock owner removes its staging file and disarms on clean shutdown.
    ("telemetry/receiver/write_guard.py", "_write", "unlink"),
    ("telemetry/receiver/write_guard.py", "finish", "unlink"),
    # Producer markers: own temp and files at exit, and a dead producer's files (free lock) by readers.
    ("telemetry/receiver/process.py", "_unlink", "unlink"),
    # Ephemeral capture socket and receiver-owned 0600 spool files only.
    ("telemetry/receiver/capture.py", "_bind_socket", "unlink"),
    ("telemetry/receiver/capture.py", "close", "unlink"),
    ("telemetry/spool.py", "open_and_cleanup", "unlink"),
    ("telemetry/spool.py", "create_file", "unlink"),
    ("telemetry/spool.py", "_purge_locked", "unlink"),
    ("core/transcript_recovery/__init__.py", "_unlink_if_present", "unlink"),
    ("diagnostics/tui_stalls.py", "_append_bounded_record", "unlink"),
    ("mcp/management.py", "_atomic_json", "unlink"),
    ("mcp/oauth_store.py", "_publish_locked", "unlink"),
    ("mcp/stderr_log.py", "_rotate", "unlink"),
    ("project_inbox_sent/__init__.py", "_delete_spill", "unlink"),
    ("memory/auto.py", "_append_diagnostic_record", "unlink"),
    ("memory/entry_access.py", "_refresh_entry_memory_mirror", "unlink"),
    ("memory/entry_history.py", "_rollback_memory_migration_for_test", "unlink"),
    ("memory/reconciliation_state.py", "_publish_bytes", "unlink"),
    ("memory/reconciliation_state.py", "_write_receipt_archive", "unlink"),
    ("project_inbox.py", "_prune_done", "unlink"),
    ("project_inbox.py", "claim_wake", "unlink"),
    ("project_inbox.py", "_delete_terminal_records", "unlink"),
    ("project_inbox.py", "_remove_terminal_body", "unlink"),
    ("project_memory_history.py", "_prune_versions", "unlink"),
    ("project_memory_history.py", "_publish_mirror_file", "unlink"),
    ("project_registry.py", "create_project", "unlink"),
    ("providers/stream_diagnostics.py", "write_stream_diagnostic", "unlink"),
    ("remote_sync/__init__.py", "_rewrite_cwd", "unlink"),
    ("remote_sync/memory.py", "_atomic_copy_file", "unlink"),
    ("remote_sync/memory.py", "_atomic_write_file", "unlink"),
    ("remote_sync/memory.py", "_copy_memory_file", "unlink"),
    ("remote_sync/project_publish.py", "_prune_versions", "unlink"),
    ("remote_sync/project_publish.py", "_remove_incoming", "unlink"),
    ("remote_sync/project_publish.py", "atomic_publish_file", "unlink"),
    ("runtime/loop/persistence.py", "_unlink", "unlink"),
    ("server/transport.py", "_unlink_if_owned", "unlink"),
    ("server/transport.py", "remove_connection_file", "unlink"),
    ("server/transport.py", "write_connection_file", "unlink"),
    ("web_devices/__init__.py", "_publish", "unlink"),
    ("storage_format.py", "_publish_manifest", "unlink"),
    ("storage_format.py", "delete", "unlink"),
    ("session_retention/transaction.py", "_unlink_tree_entry", "unlink"),
    ("tools/_atomic_replace.py", "atomic_create", "unlink"),
    ("tools/_atomic_replace.py", "atomic_replace", "unlink"),
    # Removes only private .zeta-edit.* staged/backup temps in stage_replacement; retains backups on rollback failure.
    ("tools/_atomic_replace.py", "unlink", "unlink"),
    ("tools/_shared/background_output_archive.py", "_remove_generated_log", "unlink"),
    ("tools/_shared/tool_process_record.py", "remove", "unlink"),
    ("tools/_shared/tool_process_record.py", "clear_external_record", "unlink"),
    ("tools/_shared/tool_process_record.py", "sweep", "unlink"),
    ("attention_forks.py", "remove_attention_source_links", "unlink"),
    ("attention_replies.py", "stage", "unlink"),
    ("attention_replies.py", "_send_staged_locked", "unlink"),
    ("attention_replies.py", "_recover_locked", "unlink"),
    ("attention_replies.py", "_cleanup", "unlink"),
    ("tools/_spill.py", "_evict_before", "unlink"),
    ("tools/_spill.py", "temporary_file", "unlink"),
    ("tools/_spill.py", "_try_unlink", "unlink"),
    ("tools/_spill.py", "_unlink_if_safe", "unlink"),
    ("transcript_search/index.py", "_remove_sqlite_sidecars", "unlink"),
    ("transcript_search/index.py", "_replacement_database", "unlink"),
    ("transcript_search/index.py", "_discard_staging", "unlink"),
    ("transcript_search/index.py", "_clear_legacy_build_marker", "unlink"),
    ("tui/paste_runtime/__init__.py", "_delete_staged", "unlink"),
    # private capture files and a failed model download's partial file
    ("voice/audio.py", "remove_file", "unlink"),
    ("voice/whisper_cpp.py", "download_model", "unlink"),
    # staged temp-file cleanup on failed atomic fleet presence / machine-id write
    ("fleet/machine_identity.py", "_publish_id", "unlink"),
    ("core/session_execution/lifetime.py", "publish", "unlink"),
}

_VARIANT_APPEND_SEAMS = {
    ("project_registry.py", "_update_sessions_locked", "publish_append"),
}

_APPEND_PUBLICATION = {
    ("memory/reconciliation_state.py", "_append_receipt_archive", "append"),
    ("diagnostics/tui_stalls.py", "_append_bounded_record", "append"),
    ("core/store/_log.py", "_write_bytes", "append"),
    ("tui/stderr_capture.py", "_open_capture", "append"),
    # the detached upgrade coordinator's own output, under run/upgrade (outside backups)
    ("upgrade/coordinator.py", "spawn_apply", "append"),
}

# p07 owns remote project publication. It is authoritative, not a derived or
# ephemeral bypass, and remains visible here until that lane gates it.
_REMOTE_PROJECT_PUBLICATION_P07 = {
    item
    for item in _DURABILITY_CALLBACKS | _RAW_PUBLICATION
    if item[0] == "remote_sync/project_publish.py"
}


def test_all_direct_publication_paths_are_classified() -> None:
    root = Path(__file__).parents[1] / "src" / "zeta"
    found_callbacks: set[tuple[str, str, str]] = set()
    found_raw: set[tuple[str, str, str]] = set()
    found_append: set[tuple[str, str, str]] = set()
    found_delete: set[tuple[str, str, str]] = set()
    found_variant_append: set[tuple[str, str, str]] = set()
    for path in root.rglob("*.py"):
        if "tests" in path.parts:
            continue
        tree = ast.parse(path.read_text())

        class Visitor(ast.NodeVisitor):
            def __init__(self, source: Path) -> None:
                self.source = source
                self.functions: list[str] = []

            def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
                self.functions.append(node.name)
                self.generic_visit(node)
                self.functions.pop()

            visit_AsyncFunctionDef = visit_FunctionDef

            def visit_Call(self, node: ast.Call) -> None:
                relative = self.source.relative_to(root).as_posix()
                function = self.functions[-1] if self.functions else "<module>"
                if isinstance(node.func, ast.Name):
                    name = node.func.id
                elif isinstance(node.func, ast.Attribute):
                    name = node.func.attr
                else:
                    name = ""
                if name in {
                    "atomic_publish_file",
                    "write_json_file",
                    "write_session_file_if_absent",
                }:
                    found_callbacks.add((relative, function, name))
                if name == "publish_append":
                    found_variant_append.add((relative, function, name))
                if name == "unlink":
                    found_delete.add((relative, function, name))
                if (
                    isinstance(node.func, ast.Attribute)
                    and isinstance(node.func.value, ast.Name)
                    and node.func.value.id == "os"
                    and node.func.attr in {"replace", "rename"}
                ):
                    found_raw.add((relative, function, f"os.{node.func.attr}"))
                if any(
                    isinstance(item, ast.Attribute) and item.attr == "O_APPEND"
                    for item in ast.walk(node)
                ):
                    found_append.add((relative, function, "append"))
                self.generic_visit(node)

        Visitor(path).visit(tree)

    assert found_callbacks == _DURABILITY_CALLBACKS
    assert found_raw == _RAW_PUBLICATION
    assert found_append == _APPEND_PUBLICATION
    assert found_delete == _RAW_DELETION
    assert found_variant_append == _VARIANT_APPEND_SEAMS
    assert _REMOTE_PROJECT_PUBLICATION_P07
