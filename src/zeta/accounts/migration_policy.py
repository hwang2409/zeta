"""Decide which credential to retain on a legacy login collision."""

from enum import Enum

from ..oauth import OAuthTokens


class UnreadableLogin(Enum):
    TOKENS = "unreadable"


class LoginToKeep(Enum):
    """Which login migration keeps when legacy and account credentials meet."""

    LEGACY = "legacy"
    ACCOUNT = "account"
    BOTH = "both"


def choose_login(
    account: OAuthTokens | None | UnreadableLogin, legacy: OAuthTokens | None | UnreadableLogin
) -> LoginToKeep:
    """Choose between accounts/<p>/default/oauth.json and a legacy <p>-oauth.json.

    The newer login has the later expires_at: every refresh moves it forward.
    mtime is not used because copying or restoring a home resets mtimes, so an
    older token can carry the newer mtime. A missing account file lets the
    legacy login win; anything that cannot prove which is newer (a tie, an
    unreadable file, a missing expires_at, which reads as 0) keeps both files.
    """

    if account is None:
        return LoginToKeep.LEGACY
    # compare parsed tokens only: two unreadable files are equal sentinels
    if not isinstance(account, OAuthTokens) or not isinstance(legacy, OAuthTokens):
        return LoginToKeep.BOTH
    if account == legacy:
        return LoginToKeep.ACCOUNT
    if not min(account.expires_at, legacy.expires_at) > 0:
        return LoginToKeep.BOTH
    if legacy.expires_at > account.expires_at:
        return LoginToKeep.LEGACY
    if account.expires_at > legacy.expires_at:
        return LoginToKeep.ACCOUNT
    return LoginToKeep.BOTH
