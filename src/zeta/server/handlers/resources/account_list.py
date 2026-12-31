"""Negotiated account catalog and login, and the machine-wide account pool."""

from types import SimpleNamespace

from ...resource_protocol import Access, ResourceMethod

FEATURE = "account_list_idle_v1"


async def account_list(client, request_id, params, controller):
    from ...accounts import list_account_catalog
    from ...resource_protocol import require_params

    require_params(params)
    return await list_account_catalog(client, controller.runtime)


async def login_start(client, request_id, params, controller):
    from ...resource_protocol import require_params

    optional = ("account", "profile") if params.get("provider") == "openai" else ("account",)
    require_params(params, "provider", optional=optional)
    return await client.logins.login_start(params, named_accounts=True)


METHODS = (
    ResourceMethod("account_list", Access.CONTROLLER_READ, account_list, "1.1", extends_legacy=True),
    ResourceMethod("login_start", Access.CONTROLLER_WRITE, login_start, "1.1", extends_legacy=True),
)


def project_pool(status):
    """The public pool rows: no identity, credential, session, or attention id."""
    if status is None:
        return {"accounts": [], "alert": None}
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
    }


async def account_pool_status(client, request_id, params, controller):
    from ....accounts import AccountError, AccountStore
    from ....core.session import account_home
    from ...protocol import ErrorDescriptor
    from ...resource_protocol import require_params, run_owner

    require_params(params)
    context = getattr(controller.runtime.loop, "account_context", None)

    def read():
        store = context.store if context is not None else AccountStore(account_home(client.server.home))
        return store.pool.status()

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
