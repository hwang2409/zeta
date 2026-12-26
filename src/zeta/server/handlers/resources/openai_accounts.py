"""Negotiated static-key import; credential input is never projected."""

from ....accounts import AccountError, AccountId, AccountLockBusyError, login
from ....accounts.static import valid_api_key
from ....models.catalog import ENDPOINT_SLUG
from ...resource_protocol import Access, ResourceMethod, require_params

FEATURE = "openai_account_import_v1"


async def account_import_key(client, request_id, params, controller):
    from ...protocol import (
        ErrorDescriptor,
        ProtocolError,
        invalid_resource_params,
        resource_error,
    )

    require_params(params, "provider", "account", "key", optional=("profile", "replace"))
    profile = params.get("profile")
    replace = params.get("replace", False)
    key = params["key"]
    if (
        params["provider"] != "openai" or type(replace) is not bool or not valid_api_key(key)
        or ("profile" in params and (type(profile) is not str or not ENDPOINT_SLUG.fullmatch(profile)))
    ):
        raise invalid_resource_params()
    label = params["account"]
    if type(label) is not str or not 1 <= len(label) <= 32 or not label.isascii():
        raise invalid_resource_params()
    try:
        account = AccountId("openai", label)
    except ValueError:
        raise invalid_resource_params() from None

    def publish():
        try:
            return login.import_openai_key(
                client.server.home, account.name, key, profile=profile, replace_existing=replace,
            )
        except AccountLockBusyError:
            raise resource_error(ErrorDescriptor.RESOURCE_BUSY) from None
        except AccountError:
            raise invalid_resource_params(reason="account_import_refused") from None
        except Exception:  # noqa: BLE001 - no credential-bearing exception may cross this seam
            raise ProtocolError(ErrorDescriptor.INTERNAL_ERROR, ErrorDescriptor.INTERNAL_ERROR.meaning) from None

    published = await client.connections.run_blocking(publish)
    return {"account": str(published), "state": "succeeded"}


METHODS = (ResourceMethod("account_import_key", Access.CONTROLLER_WRITE, account_import_key, "1.1"),)
