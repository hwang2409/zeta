"""A configured host grant is neither a process default nor a project grant."""

import httpx
import pytest

from zeta.watch.authority import WatchAccessRefused, github_authority
from zeta.watch.github import EvidenceUnavailable
from zeta.watch.polling import Repository

REPO = Repository("github.com", "owner/repo")


def test_grant_revalidation_refuses_narrower_principal_and_changed_credential(monkeypatch):
    paths = []

    def respond(request):
        paths.append(request.url.path)
        value = {"id": 202} if request.url.path == "/user" else {"id": 303, "full_name": "Owner/Repo"}
        return httpx.Response(200, json=value, headers={"X-OAuth-Scopes": "repo"})

    transport = httpx.MockTransport(respond)
    monkeypatch.setenv("ZETA_WATCH_GITHUB_TOKEN", "ghp_" + "x" * 36)
    with github_authority(REPO, host_owner=True, transport=transport) as (grant, read):
        expected = grant.binding()
        assert read("/repos/owner/repo") == {"id": 303, "full_name": "Owner/Repo"}
        with pytest.raises(EvidenceUnavailable, match="outside repository scope"):
            read("/repos/different/private")
    before = list(paths)
    with pytest.raises(WatchAccessRefused, match="no matching host"):
        with github_authority(REPO, host_owner=False, expected=expected, transport=transport):
            pytest.fail("narrower client must not receive provider facts")
    monkeypatch.setenv("ZETA_WATCH_GITHUB_TOKEN", "ghp_" + "y" * 36)
    with pytest.raises(WatchAccessRefused, match="credential has changed"):
        with github_authority(REPO, host_owner=True, expected=expected, transport=transport):
            pytest.fail("takeover must not repin the credential")
    assert paths == before


def test_same_credential_loses_access_on_repo_entitlement_change(monkeypatch):
    monkeypatch.setenv("ZETA_WATCH_GITHUB_TOKEN", "ghp_" + "x" * 36)
    repository_id = 303

    def respond(request):
        value = {"id": 202} if request.url.path == "/user" else {"id": repository_id, "full_name": "Owner/Repo"}
        return httpx.Response(200, json=value)

    transport = httpx.MockTransport(respond)
    with github_authority(REPO, host_owner=True, transport=transport) as (grant, _):
        expected = grant.binding()
    repository_id = 304
    with pytest.raises(WatchAccessRefused, match="grant has changed"):
        with github_authority(REPO, host_owner=True, expected=expected, transport=transport):
            pytest.fail("recreated repository does not inherit the watch grant")
