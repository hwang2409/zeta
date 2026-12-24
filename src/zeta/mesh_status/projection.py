"""Shared local/parent status projection and closed display text."""

from ..authority import wire as w


def request(operation, params):
    params = w.decode(params)
    keys = {"get": "", "publish": "expected_revision lanes blockers recent_merges",
            "rotate": "expected_revision", "recover": "expected_state confirm"}
    w.exact(params, keys[operation])
    if operation in ("publish", "rotate"):
        w.integer(params["expected_revision"])
    if operation == "recover":
        w.require(params["confirm"] is True, "confirmation_required")
        w.enum(params["expected_state"], ("absent", "corrupt"))
    return params


def local_view(local, *, viewed, owner):
    return {"scope": "parent" if viewed and owner and viewed != owner else "local",
            "owner_session_id": owner, **local}


def local_label(view):
    prefix = "parent mesh status" if view["scope"] == "parent" else "mesh status"
    status = view["status"]
    if status is None:
        return f"{prefix}: {view['state']}"
    return f"{prefix}: revision {status['revision']} · {status['observed']['runtime']['state']} · {view['delivery']}"


def event_label(event, data):
    if event == "mesh_status_invalidated":
        return f"mesh status removed: {len(data['heads'])} · {data['reason']}"
    if event == "mesh_status_verified":
        return f"mesh status verified: {data['device_id']} · revision {data['revision']}"
    return local_label({"scope": data.get("scope", "local"), "status": data["status"], "delivery": data["delivery"]})
