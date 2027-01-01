"""The local upgrade coordinator for this server's home: plan, status, and a confirmed apply.

Apply starts a detached coordinator, which drains this server like every other
host; the reply returns before that. Git, disk, and record reads run off the loop.
Every reply shows only the hosts and roots the connection's read scope may read.
"""

import os

from ..resource_protocol import Access, ResourceMethod, require_params

FEATURE = "upgrade_v1"


def _scope(server):
    from ..session_visibility import list_scope

    return list_scope(server)  # None (unresolved): no root is visible


def scoped(scope, manager, view: dict, *, status: bool = False) -> dict:
    """Blocking: a plan or status cut to the connection's read scope; the local CLI and TUI see all."""
    from ...upgrade.report import scope_plan, scope_status
    from ..session_visibility import visible_sessions

    hosts = (view["attempt"] or {"hosts": []})["hosts"] if status else view["hosts"]
    visible = visible_sessions(scope, manager, (root for host in hosts for root in host["roots"]))
    return (scope_status if status else scope_plan)(view, visible, os.getpid())


async def upgrade_plan(client, request_id, params, controller):
    from ...upgrade import coordinator

    require_params(params)
    # The fetch uses the user's Git credentials and network: only a controller may start one.
    fetch = client.role == "controller"
    server = client.server
    scope = _scope(server)
    return await client.connections.run_blocking(
        lambda: scoped(scope, server.manager, coordinator.plan(server.home, fetch=fetch).to_json()))


async def upgrade_status(client, request_id, params, controller):
    from ...upgrade import coordinator

    require_params(params)
    server = client.server
    scope = _scope(server)
    return await client.connections.run_blocking(
        lambda: scoped(scope, server.manager, coordinator.status(server.home), status=True))


async def upgrade_apply(client, request_id, params, controller):
    from ...upgrade import coordinator
    from ...upgrade._install import is_sha
    from ...upgrade.report import target_moved
    from ..protocol import invalid_resource_params

    require_params(params, "target")
    target = params["target"]
    if not is_sha(target):
        raise invalid_resource_params()
    server = client.server
    scope = _scope(server)

    def start() -> dict:
        try:
            plan = coordinator.plan(server.home, fetch=False)
            blockers = scoped(scope, server.manager, plan.to_json())["blockers"]
            if plan.to_sha != target:
                return {"state": "refused", "reason": f"{target_moved(plan.to_sha, blockers)}; plan again"}
            if plan.blockers or plan.up_to_date:
                return {"state": "refused", "reason": "; ".join(blockers) or "already up to date"}
            coordinator.spawn_apply(server.home, target)
        except (coordinator.UpgradeError, OSError) as exc:
            return {"state": "refused", "reason": str(exc)}
        return {"state": "started"}

    return await client.connections.run_blocking(start)


METHODS = (
    ResourceMethod("upgrade_plan", Access.READ, upgrade_plan, since="1.2"),
    ResourceMethod("upgrade_status", Access.READ, upgrade_status, since="1.2"),
    ResourceMethod("upgrade_apply", Access.CONTROLLER_WRITE, upgrade_apply, since="1.2"),
)
