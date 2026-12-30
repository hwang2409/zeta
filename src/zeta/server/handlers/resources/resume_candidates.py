"""The first-screen resume choice: recent sessions of serve's launch project with children
a resume recovers. The TUI shows the same projection (``zeta.core.resume_candidates``)."""

from ....core.resume_candidates import resume_candidates as read_candidates
from ...resource_protocol import Access, ResourceMethod, require_params

FEATURE = "resume_candidates_v1"


async def resume_candidates(client, request_id, params, controller):
    del request_id, controller
    require_params(params)
    server = client.server
    scope = server.read_scope()
    cwd = str(server.controllers.attached().runtime.cwd)

    def read() -> dict[str, object]:
        registry = server.manager.project_registry
        project_id = scope.resolve(registry.list_projects_read_only()) if registry is not None else scope.project_id
        found = read_candidates(server.manager, project_id=project_id, cwd=cwd)
        return {"sessions": [candidate.to_dict() for candidate in found]}

    return await client.connections.run_blocking(read)


METHODS = (ResourceMethod("resume_candidates", Access.READ, resume_candidates),)
