"""The production Google login entry is informational, not a provider adapter."""

GOOGLE_LOGIN_LABEL = "Google Antigravity (unsupported; account suspension risk)"
GOOGLE_LOGIN_HELP = (
    "Google Antigravity integration is unavailable until separately provisioned and authorized."
)


class GoogleIntegrationUnavailable(RuntimeError):
    def __init__(self) -> None:
        super().__init__(GOOGLE_LOGIN_HELP)


def require_login_available(provider: str) -> None:
    if provider == "google":
        raise GoogleIntegrationUnavailable
