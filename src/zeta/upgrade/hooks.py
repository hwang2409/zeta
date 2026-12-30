"""Inert host upgrade seams. Keep this leaf free of host and lifecycle imports."""


def cli_startup() -> None:
    """Enter the installed launcher before process naming or host imports."""


async def tui_startup(app: object) -> None:
    """Reach prompt preparation after ordinary TUI activation."""


def tui_admission(pipeline: object, message: object) -> None:
    """Reach the submission queue, including wakes and completion messages."""


async def serve_startup(server: object) -> None:
    """Reach listener startup after validating the server settings."""


def serve_admission(controllers: object, session_id: str) -> None:
    """Reach the controller's exact-session reservation path."""


def runtime_admission(loop: object, *, notification_turn: bool) -> None:
    """Enter shared runtime turn execution before budget preparation."""
