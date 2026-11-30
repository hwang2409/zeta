"""Register a non-Git directory as a project, as `zeta project init` does from a terminal."""

from __future__ import annotations

import os
from pathlib import Path

from ....core.project_context import discover_project
from ....core.session import login_home
from ....project_errors import ProjectRegistryBusyError, ProjectRegistryError
from ....project_schema import validate_project_name
from ....tools._shared.sandbox import _path_from_fd
from ...resource_protocol import Access, ResourceMethod, require_params
from .project_writes import _projects

FEATURE = "project_init_v1"


def _canonical(directory: str) -> Path:
    """Resolve links and, on a case-insensitive disk, the stored letter case."""

    descriptor = os.open(Path(directory).resolve(), os.O_RDONLY | os.O_DIRECTORY)
    try:
        return Path(_path_from_fd(descriptor))
    except OSError:
        # shortcut: a host with neither F_GETPATH nor /proc keeps the given letter case, so on a
        # case-insensitive disk two spellings can register twice; add its fd-path API if zeta ships there.
        return Path(directory).resolve()
    finally:
        os.close(descriptor)


def _init(registry, zeta_home: Path, raw_directory: str, name: str | None) -> dict:
    from ...protocol import (
        ErrorDescriptor,
        ProtocolError,
        invalid_resource_params,
        resource_error,
    )

    try:
        try:
            directory = _canonical(raw_directory)
        except OSError:
            raise invalid_resource_params(reason="not_a_directory") from None
        home = login_home()
        zeta_home = _canonical(str(zeta_home))
        if directory == home:
            raise invalid_resource_params(reason="home_directory")
        if directory == Path(directory.anchor):
            raise invalid_resource_params(reason="filesystem_root")
        if directory in home.parents:
            # Every non-Git directory of every user would join this project.
            raise invalid_resource_params(reason="contains_home_directory")
        if directory == zeta_home or zeta_home in directory.parents:
            raise invalid_resource_params(reason="inside_zeta_home")
        enclosing = registry.find_for_directory(directory)
        if enclosing is not None:
            return _result(enclosing, directory, created=False)
        # Discovery owns the Git rules that sessions use.
        discovery = discover_project(directory, user_home=home)
        if discovery.common_dir is not None:
            # A Git checkout gets its project at its primary root when a session starts there.
            raise invalid_resource_params(reason="inside_git_repository")
        if discovery.git_unavailable:
            raise invalid_resource_params(reason="git_unavailable")
        project, created = registry.ensure_project_for_directory(directory, name=name, scope="directory")
        return _result(project, directory, created=created)
    except ProjectRegistryBusyError:
        raise resource_error(ErrorDescriptor.RESOURCE_BUSY) from None
    except ProjectRegistryError:
        raise ProtocolError(ErrorDescriptor.INTERNAL_ERROR, "project storage is invalid or unavailable") from None


def _result(project, directory: Path, *, created: bool) -> dict:
    from ...protocol import invalid_resource_params

    if Path(project.canonical_integration_root) != directory:
        raise invalid_resource_params(reason="inside_project", detail=project.project_id)
    return {"data": {
        "project_id": project.project_id,
        "name": project.name,
        "root": project.canonical_integration_root,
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
    home = client.server.home
    return await client.connections.run_blocking(lambda: _init(registry, home, directory, name))


METHODS = (ResourceMethod("project_init", Access.CONTROLLER_WRITE, project_init),)
