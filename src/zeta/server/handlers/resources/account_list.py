"""Negotiated account catalog and login, and the machine-wide account pool."""

from types import SimpleNamespace

from ...resource_protocol import Access, ResourceMethod

FEATURE = "account_list_idle_v1"
# login_start {provider, account, new: true} (with or without remote: true)
ADD_FEATURE = "account_add_v1"
# login_start {account, remote: true} and login_complete/status/cancel by login_id
REMOTE_FEATURE = "account_login_remote_v1"
_ACCOUNT_DEFAULT_LOCK_SECONDS = 1.0


async def account_list(client, request_id, params, controller):
    from ...accounts import list_account_catalog
    from ...resource_protocol import require_params

    require_params(params)
    return await list_account_catalog(client, controller.runtime)


async def login_start(client, request_id, params, controller):
    from ...protocol import invalid_resource_params
    from ...resource_protocol import require_params

    new_account = "new" in params
    if new_account and (ADD_FEATURE not in client.features or params["new"] is not True):
        raise invalid_resource_params()
    if "remote" in params:
        if REMOTE_FEATURE not in client.features or params["remote"] is not True:
            raise invalid_resource_params()
        if new_account:
            require_params(params, "provider", "account", "new", "remote")
            return await client.logins.login_start_remote(params, new_account=True)
        require_params(params, "account", "remote", optional=("provider",))
        return await client.logins.login_start_remote(params)
    if new_account:
        optional = ("profile",) if params.get("provider") == "openai" else ()
        require_params(params, "provider", "account", "new", optional=optional)
        return await client.logins.login_start(params, named_accounts=True, new_account=True)
    optional = ("account", "profile") if params.get("provider") == "openai" else ("account",)
    require_params(params, "provider", optional=optional)
    return await client.logins.login_start(params, named_accounts=True)


METHODS = (
    ResourceMethod("account_list", Access.CONTROLLER_READ, account_list, "1.1", extends_legacy=True),
    ResourceMethod("login_start", Access.CONTROLLER_WRITE, login_start, "1.1", extends_legacy=True),
)


def project_pool(read):
    """The public pool rows and model classes: no identity, credential, session, or attention id."""
    status, classes = read
    projected = [{"name": name, "models": list(models)} for name, models in classes]
    if status is None:
        return {"accounts": [], "alert": None, "classes": projected}
    alert = status.alert
    return {
        "accounts": [
            {
                "account": str(row.account), "label": row.label, "headroom": row.headroom,
                "picks": row.picks, "extra_usage": row.extra_usage, "login_since": row.login_since,
                "mark": None if row.mark is None else {"cause": row.mark.cause, "until": row.mark.until},
            }
            for row in status.accounts
        ],
        "alert": None if alert is None else {
            name: alert[name] for name in ("episode", "accounts", "classes", "refs", "opened_at")
        },
        "classes": projected,
    }


async def account_pool_status(client, request_id, params, controller):
    from ....accounts import AccountError, AccountStore
    from ....core.session import account_home
    from ...protocol import ErrorDescriptor
    from ...resource_protocol import require_params, run_owner

    require_params(params)

    def read():
        from ....config.settings import load_settings
        from ....models.classes import model_class_rows

        # the pool is files only: no session or controller is needed to read it
        status = AccountStore(account_home(client.server.home)).pool.status()
        # the same class rows as /accounts: each configured class and the default, in failover order
        return status, model_class_rows(load_settings(home=client.server.home).settings.model_classes)

    return await run_owner(
        client, read, family="account", project=project_pool,
        owner_error=(AccountError, OSError, RecursionError, ValueError),
        errors={None: ErrorDescriptor.STATE_READ_UNAVAILABLE},
    )


# account_pool_v1: a second family in this module (resources/ is at its file cap)
pool = SimpleNamespace(
    FEATURE="account_pool_v1",
    METHODS=(ResourceMethod("account_pool_status", Access.CONTROLLER_READ, account_pool_status),),
)


async def account_set_default(client, request_id, params, controller):
    from ....accounts import (
        AccountCredentialLockTimeoutError,
        AccountError,
        AccountRegistryBrokenError,
        AccountRegistryMissingError,
        AccountStore,
    )
    from ....accounts.selection import set_default_account
    from ....config.home_settings import HomeSettingsError
    from ....core.session import account_home
    from ....storage_format import StorageFormatError
    from ...protocol import ErrorDescriptor, closed_error, invalid_resource_params
    from ...resource_protocol import require_params

    require_params(params, "account")
    raw = params["account"]
    if type(raw) is not str or ":" not in raw or not 1 <= len(raw) <= 80:
        raise invalid_resource_params()
    home = client.server.home

    def commit():
        store = AccountStore(account_home(home))
        account, _ = set_default_account(
            store, home, raw, refuse_orphans=True, timeout=_ACCOUNT_DEFAULT_LOCK_SECONDS,
        )
        revision, _, _ = store.catalog_snapshot(timeout=_ACCOUNT_DEFAULT_LOCK_SECONDS)
        return {"account": str(account), "revision": revision}

    try:
        return await client.connections.run_blocking(commit)
    except AccountCredentialLockTimeoutError:
        raise closed_error(ErrorDescriptor.ACCOUNT_LOCK_TIMEOUT) from None
    except (
        AccountRegistryBrokenError, AccountRegistryMissingError, HomeSettingsError,
        OSError, RecursionError, StorageFormatError,
    ):
        raise closed_error(ErrorDescriptor.STATE_READ_UNAVAILABLE) from None
    except (ValueError, AccountError):
        raise invalid_resource_params() from None


# account_default_v1: another account family in this module (keeps resources/ within its file cap)
default = SimpleNamespace(
    FEATURE="account_default_v1",
    METHODS=(ResourceMethod("account_set_default", Access.CONTROLLER_WRITE, account_set_default),),
)
