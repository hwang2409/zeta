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


def verified_hint(unit, dispositions):
    shell, head = unit["shell"], unit["head"]
    return {"mesh_id": shell["mesh_id"], "device_id": shell["device_id"], "orchestrator_id": shell["orchestrator_id"],
            "revision": head["revision"], "identity_revision": unit["identity_revision"],
            "presentation_state": shell["presentation_state"], "dispositions": dispositions}


def event_label(event, data):
    if event == "mesh_status_invalidated":
        reason = data["reason"]
        state = "security invalidated" if reason == "authority_changed" else "offline" if reason in ("expired", "rotated") else "superseded"
        return f"mesh status: {len(data['heads'])} · {state}"
    if event == "mesh_status_verified":
        prefix = f"mesh status: {data['device_id']} · {data['presentation_state']} · revision {data['revision']}"
        opened = [row["reason"].replace("_", " ") for row in data["dispositions"] if row["phase"] == "open"]
        return f"{prefix} · {', '.join(sorted(set(opened)))}" if opened else prefix
    return local_label({"scope": data.get("scope", "local"), "status": data["status"], "delivery": data["delivery"]})
