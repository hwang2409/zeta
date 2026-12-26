"""Shared remote-transfer errors."""


class RemoteSyncError(ValueError):
    """A transfer was unsafe or conflicted with newer state."""


class RemoteSessionPendingError(RemoteSyncError):
    """The source owns unfinished session initialization."""

    code = "remote_session_operation_pending"
    retryable = True

    def __init__(self) -> None:
        super().__init__(
            "remote session operation is pending; open or retry the exact operation "
            "on the source, then retry sync"
        )


__all__ = ["RemoteSessionPendingError", "RemoteSyncError"]
