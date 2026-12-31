"""The local upgrade coordinator for this server's home: plan, status, and a confirmed apply.

Apply starts a detached coordinator, which drains this server like every other
host; the reply returns before that. Git, disk, and record reads run off the loop.
"""

from ..resource_protocol import Access, ResourceMethod, require_params

FEATURE = "upgrade_v1"


async def upgrade_plan(client, request_id, params, controller):
    from ...upgrade import coordinator

    require_params(params)
    # The fetch uses the user's Git credentials and network: only a controller may start one.
    fetch = client.role == "controller"
    return await client.connections.run_blocking(
        lambda: coordinator.plan(client.server.home, fetch=fetch).to_json())


async def upgrade_status(client, request_id, params, controller):
    from ...upgrade import coordinator

    require_params(params)
    return await client.connections.run_blocking(lambda: coordinator.status(client.server.home))


async def upgrade_apply(client, request_id, params, controller):
    from ...upgrade import coordinator
    from ...upgrade._install import is_sha
    from ...upgrade.report import target_moved
    from ..protocol import invalid_resource_params

    require_params(params, "target")
    target = params["target"]
    if not is_sha(target):
        raise invalid_resource_params()
    home = client.server.home

    def start() -> dict:
        try:
            plan = coordinator.plan(home, fetch=False)
            if plan.to_sha != target:
                return {"state": "refused", "reason": f"{target_moved(plan.to_sha, plan.blockers)}; plan again"}
            if plan.blockers or plan.up_to_date:
                return {"state": "refused", "reason": "; ".join(plan.blockers) or "already up to date"}
            coordinator.spawn_apply(home, target)
        except (coordinator.UpgradeError, OSError) as exc:
            return {"state": "refused", "reason": str(exc)}
        return {"state": "started"}

    return await client.connections.run_blocking(start)


METHODS = (
    ResourceMethod("upgrade_plan", Access.READ, upgrade_plan, since="1.2"),
    ResourceMethod("upgrade_status", Access.READ, upgrade_status, since="1.2"),
    ResourceMethod("upgrade_apply", Access.CONTROLLER_WRITE, upgrade_apply, since="1.2"),
)
