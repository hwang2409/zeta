"""Fleet presence, stable machine identity, and shared ``/fleet`` rendering."""

from ..machine_identity import MachineIdError as FleetMachineIdError
from ..machine_identity import ensure_machine_id, valid_machine_id
from .machine import display_hostname
from .presence import (
    DEFAULT_PAGE_LIMIT,
    DEFAULT_ROLE,
    FLEET_SURFACES,
    MAX_PAGE_LIMIT,
    FleetAddress,
    FleetListSnapshot,
    FleetPresenceError,
    FleetRootLock,
    FleetRootPresence,
    activate_root_presence,
    deactivate_root_presence,
    fleet_root_lock,
    list_active_fleet_roots,
    read_fleet_list_page,
    read_verified_presence_locked,
)
from .slash import format_fleet_list, run_fleet_slash

__all__ = [
    "DEFAULT_PAGE_LIMIT",
    "DEFAULT_ROLE",
    "FLEET_SURFACES",
    "MAX_PAGE_LIMIT",
    "FleetAddress",
    "FleetListSnapshot",
    "FleetMachineIdError",
    "FleetPresenceError",
    "FleetRootLock",
    "FleetRootPresence",
    "activate_root_presence",
    "deactivate_root_presence",
    "display_hostname",
    "ensure_machine_id",
    "fleet_root_lock",
    "format_fleet_list",
    "list_active_fleet_roots",
    "read_fleet_list_page",
    "read_verified_presence_locked",
    "run_fleet_slash",
    "valid_machine_id",
]
