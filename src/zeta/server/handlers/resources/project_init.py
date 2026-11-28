"""Register a non-Git directory as a project, as `zeta project init` does from a terminal."""

from __future__ import annotations

from pathlib import Path

from ....core.project_context import discover_project
from ....project_errors import ProjectRegistryBusyError, ProjectRegistryError
from ....project_schema import validate_project_name
from ...resource_protocol import Access, ResourceMethod, require_params
from .project_writes import _projects

FEATURE = "project_init_v1"


def _init(registry, directory: Path, name: str | None) -> dict:
    from ...protocol import (
        ErrorDescriptor,
        ProtocolError,
        invalid_resource_params,
        resource_error,
    )

    try:
        if not directory.is_dir():
            raise invalid_resource_params(reason="not_a_directory")
        # Discovery owns the `$HOME`, filesystem-root, and Git rules that sessions use.
        discovery = discover_project(directory)
        if directory == discovery.user_home:
            raise invalid_resource_params(reason="home_directory")
        if directory == discovery.filesystem_root:
            raise invalid_resource_params(reason="filesystem_root")
        enclosing = registry.find_for_directory(directory)
        created = enclosing is None
        if enclosing is not None and Path(enclosing.canonical_integration_root) != directory:
            raise invalid_resource_params(reason="inside_project", detail=enclosing.project_id)
        if created and discovery.common_dir is not None:
            # A Git checkout gets its project at its primary root when a session starts there.
            raise invalid_resource_params(reason="inside_git_repository")
        if created and discovery.git_unavailable:
            raise invalid_resource_params(reason="git_unavailable")
        project = enclosing or registry.find_or_create_for_directory(directory, name=name, scope="directory")
    except ProjectRegistryBusyError:
        raise resource_error(ErrorDescriptor.RESOURCE_BUSY) from None
    except ProjectRegistryError:
        raise ProtocolError(ErrorDescriptor.INTERNAL_ERROR, "project storage is invalid or unavailable") from None
    return {"data": {
        "project_id": project.project_id,
        "name": project.name,
        "root": project.canonical_integration_root,
        # shortcut: two racing first calls both report created; the registry still keeps one project.
        "created": created,
    }}


async def project_init(client, request_id, params, controller):
    from ...protocol import invalid_resource_params

    require_params(params, "directory", optional=("name",))
    directory, name = params["directory"], params.get("name")
    if type(directory) is not str or "\0" in directory or not 0 < len(directory) <= 4096:
        raise invalid_resource_params()
    if name is not None:
        try:
            validate_project_name(name)
        except ValueError:
            raise invalid_resource_params(reason="invalid_name") from None
    if not Path(directory).is_absolute():
        raise invalid_resource_params(reason="relative_path")
    registry = _projects(client).registry
    return await client.connections.run_blocking(lambda: _init(registry, Path(directory).resolve(), name))


METHODS = (ResourceMethod("project_init", Access.CONTROLLER_WRITE, project_init),)
