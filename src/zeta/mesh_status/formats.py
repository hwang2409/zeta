"""Stored key shapes owned by the agent mesh: root authority, status, and control dispatch.

A leaf module: the stored-format registry imports it, so it imports nothing.
"""

MESH_KEY_SETS: dict[str, frozenset[str]] = {
    "mesh.root_authorization.v1": frozenset({
        "version", "challenge_id", "challenge_revision", "challenge_tbs", "handoff_secret_digest",
        "root_proof_digest", "verification_kind", "authenticator_counter", "state", "receipt_id",
        "authorized_at", "consumed_at", "canceled_at", "invalidated_at", "effect_result_digest",
    }),
    # Epoch 31: the v1 row plus nullable immutable and consumed receipt snapshots (root_effects._RECEIPT).
    "mesh.root_authorization.v2": frozenset({
        "version", "challenge_id", "challenge_revision", "challenge_tbs", "handoff_secret_digest",
        "root_proof_digest", "verification_kind", "authenticator_counter", "state", "receipt_id",
        "authorized_at", "consumed_at", "canceled_at", "invalidated_at", "effect_result_digest",
        "immutable_receipt", "consumed_receipt",
    }),
    # Epoch 31: the device-join owner file (`mesh/device_joins.v1.json`), closed by `authority.join_records`.
    "mesh.device_joins.v1": frozenset({"version", "role", "operator_root_key_id", "registry_revision", "updated_at",
                                       "reservations", "enrolled", "joins", "tombstones"}),
    "zeta.mesh_control_dispatch_v1": frozenset({"key", "version", "action", "capability",
        "canonical_request", "created_at", "expires_at"}),
    "zeta.mesh_status.v1": frozenset({"tbs", "signature"}),
    "zeta.mesh_status_receivers.v1": frozenset({"version", "state", "rebuild_started_at",
                                               "authority_digest", "heads", "shells", "authority_generation",
                                               "authority_changed_at", "current_episodes", "tombstones",
                                               "history_observed_since", "history_days"}),
}
