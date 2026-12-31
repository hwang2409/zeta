"""Negotiated account catalog and login, and the machine-wide account pool."""

from types import SimpleNamespace

from ...resource_protocol import Access, ResourceMethod

FEATURE = "account_list_idle_v1"
# login_start {account, remote: true} and login_complete/status/cancel by login_id
REMOTE_FEATURE = "account_login_remote_v1"


async def account_list(client, request_id, params, controller):
    from ...accounts import list_account_catalog
    from ...resource_protocol import require_params

    require_params(params)
    return await list_account_catalog(client, controller.runtime)


async def login_start(client, request_id, params, controller):
    from ...protocol import invalid_resource_params
    from ...resource_protocol import require_params

    if "remote" in params:
        require_params(params, "account", "remote", optional=("provider",))
        if REMOTE_FEATURE not in client.features or params["remote"] is not True:
            raise invalid_resource_params()
        return await client.logins.login_start_remote(params)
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
