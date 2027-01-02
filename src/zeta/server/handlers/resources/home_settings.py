"""Wire adapter for the existing home settings owner.

``home_settings_v1`` shipped on main before the shared resource codes; it retains its original
error descriptors and owner ``data`` such as ``current_revision`` and ``detail``.
"""

from __future__ import annotations

from ...resource_protocol import (
    Access,
    ResourceMethod,
    require_params,
    require_revision,
    restart_report,
)

FEATURE = "home_settings_v1"
MODEL_FEATURE = "home_settings_model_v1"
RULES_FEATURE = "home_settings_rules_v1"


def home_settings_error(exc) -> Exception:
    from ...protocol import ErrorDescriptor, ProtocolError, invalid_resource_params

    match exc.code:
        case "invalid_params":
            return invalid_resource_params(**exc.data)
        case "custom_home_setting":
            descriptor = ErrorDescriptor.CUSTOM_HOME_SETTING
        case "stale_revision":
            descriptor = ErrorDescriptor.STALE_REVISION
        case "settings_busy":
            descriptor = ErrorDescriptor.SETTINGS_BUSY
        case "settings_malformed":
            descriptor = ErrorDescriptor.SETTINGS_MALFORMED
        case "telemetry_unavailable":
            descriptor = ErrorDescriptor.TELEMETRY_UNAVAILABLE
        case _:
            descriptor = ErrorDescriptor.SETTINGS_UNSAFE
    # the owner's data is fixed text or a revision hash; it names no path
    return ProtocolError(descriptor, descriptor.meaning, exc.data or None)


async def home_settings_get(client, request_id, params, controller):
    from ....config.home_settings import HomeSettingsError

    require_params(params)
    features = getattr(client, "features", ())
    include_model = MODEL_FEATURE in features
    include_rules = RULES_FEATURE in features
    try:
        if include_model or include_rules:
            result = await client.server.refresh_home_settings(
                include_model=include_model, include_rules=include_rules,
            )
        else:
            result = await client.server.refresh_home_settings()
    except HomeSettingsError as exc:
        raise home_settings_error(exc) from None
    result.pop("home_yolo", None)
    return result


async def home_settings_update(client, request_id, params, controller):
    from ....config import home_settings

    require_params(params, "expected_revision", "changes")
    require_revision(params["expected_revision"], prefix="sha256:")
    revision, changes = params["expected_revision"], params["changes"]
    home = client.server.home
    features = getattr(client, "features", ())
    include_model = MODEL_FEATURE in features
    include_rules = RULES_FEATURE in features
    try:
        home_settings.parse_changes(
            revision, changes, allow_model=include_model, allow_rules=include_rules,
        )
        result = await client.server.commit_home_settings(
            lambda: home_settings.update(
                home, revision, changes,
                allow_model=include_model, allow_rules=include_rules,
                include_model=include_model, include_rules=include_rules,
            )
        )
    except home_settings.HomeSettingsError as exc:
        raise home_settings_error(exc) from None
    # Keep v1's telemetry restart reporting, including a telemetry no-op.
    telemetry = result["applied_key"] == "telemetry.enabled"
    report = await client.connections.run_blocking(
        lambda: restart_report(home, serve=telemetry, changed=telemetry)
    ) if telemetry else restart_report(home, serve=False, changed=False)
    return {"revision": result["revision"], "settings": result["settings"], "restart": report}


METHODS = (
    ResourceMethod("home_settings_get", Access.READ, home_settings_get),
    ResourceMethod("home_settings_update", Access.CONTROLLER_WRITE, home_settings_update),
)
