"""Scripted GitHub App issuance and evidence; no keys, live API, or user persona."""

from __future__ import annotations

import base64
import json
import logging
import os
import threading
import time
from datetime import UTC, datetime

import httpx
import pytest
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric import padding, rsa

from tests.support.owned import hang_guard
from tests.test_watch_host_authority import root_owner, write_watch_home
from zeta.config.settings import load_settings
from zeta.watch.authority import (
    GitHubAppIssuer,
    GitHubGrant,
    WatchAccessRefused,
    github_authority,
)
from zeta.watch.github import (
    EvidenceUnavailable,
    PullRequestChecks,
    RequiredContextsUnknown,
    RunAttempt,
    collect_pr_checks,
    collect_run_attempt,
)
from zeta.watch.github_rest import GitHubREST
from zeta.watch.host_authority import ISSUER, DeploymentGate, host_watch_effects
from zeta.watch.polling import RateLimited, Repository

REPO = Repository("github.com", "acme/widget")
HEAD = "a" * 40
BASE = "b" * 40
PR = PullRequestChecks(REPO.name, 17, HEAD)
ATTEMPT = RunAttempt(REPO.name, 7, 2)
PREFIX = f"/repos/{REPO.name}"
PR_GRANT = GitHubGrant(41, 73, 101, REPO.name, (
    "administration", "checks", "contents", "metadata", "pull_requests", "statuses",
), "managed-reader")
RUN_GRANT = GitHubGrant(41, 73, 101, REPO.name, ("actions", "metadata"), "managed-reader")


class Provider:
    def __init__(self, grant=PR_GRANT):
        self.grant = grant
        self.now = 1_800_000_000.0
        self.current = True
        self.permissions = self.grant.permission_map()
        self.effective = dict(self.permissions)
        self.installation = {"app_id": 41, "id": 73, "suspended_at": None}
        self.repositories = [{"id": 101, "full_name": REPO.name}]
        self.issued = 0
        self.requests = []
        self.ready = False
        self.force_classic_404 = False
        self.next_rules_page = False
        self.reject_membership = False
        self.revoked_bearers: set[str] = set()
        self.reject_status = 401
        self.on_evidence = None
        self.issuer = GitHubAppIssuer(
            grant, app_jwt=lambda _: "app-fixture", is_current=lambda: self.current,
            clock=lambda: self.now, monotonic=lambda: self.now, transport=httpx.MockTransport(self.respond),
        )

    def open(self, *, selector=PR, **kwargs):
        return github_authority(REPO, host_owner=True, issuer=self.issuer, selector=selector, **kwargs)

    def respond(self, request):
        assert request.url.host == "api.github.com"
        assert request.headers["x-github-api-version"] == "2022-11-28"
        path = request.url.path
        auth = request.headers["authorization"]
        self.requests.append((request.method, path, auth))
        if path == f"{PREFIX}/installation":
            assert request.method == "GET" and auth == "Bearer app-fixture"
            return httpx.Response(200, json={**self.installation, "permissions": self.permissions})
        if path == "/app/installations/73/access_tokens":
            assert request.method == "POST" and auth == "Bearer app-fixture"
            assert json.loads(request.content) == {"repository_ids": [101], "permissions": self.grant.permission_map()}
            self.issued += 1
            return httpx.Response(201, json={
                "permissions": self.effective, "token": f"installation-fixture-{self.issued}",
                "expires_at": datetime.fromtimestamp(self.now + 60, UTC).isoformat(),
            })
        token = auth.removeprefix("Bearer ")
        assert request.method == "GET" and (
            auth == f"Bearer installation-fixture-{self.issued}" or token in self.revoked_bearers
        )
        if self.on_evidence is not None and path.startswith(PREFIX):
            custom = self.on_evidence(request)
            if custom is not None:
                return custom
        if token in self.revoked_bearers:
            return httpx.Response(self.reject_status)
        if path == "/installation/repositories":
            if self.reject_membership:
                return httpx.Response(401)
            return httpx.Response(200, json={"total_count": len(self.repositories), "repositories": self.repositories})
        if self.force_classic_404 and path.endswith("/protection/required_status_checks"):
            return httpx.Response(404)
        if path == f"{PREFIX}/rules/branches/main" and self.next_rules_page:
            return httpx.Response(200, json=[], headers={"Link": f'<https://api.github.com{path}?page=2>; rel="next"'})
        return httpx.Response(200, json=self.evidence(path.removeprefix(PREFIX)))

    def evidence(self, path):
        classic = {"context": "classic", "app_id": 66}
        run = f"/actions/runs/{ATTEMPT.run_id}/attempts/{ATTEMPT.attempt}"
        repo = self.repositories[0]
        return {
            "/pulls/17": {"number": 17, "state": "open", "merged": False, "mergeable": False,
                          "head": {"sha": HEAD}, "base": {"ref": "main", "sha": BASE, "repo": repo}},
            "/branches/main": {"name": "main", "commit": {"sha": BASE}},
            "/branches/main/protection/required_status_checks": {"strict": False, "contexts": ["classic"], "checks": [classic]},
            "/rules/branches/main": [{
                "type": "required_status_checks", "ruleset_id": 20,
                "ruleset_source_type": "Organization", "ruleset_source": "acme",
                "parameters": {"strict_required_status_checks_policy": False,
                               "required_status_checks": [{"context": "inherited", "integration_id": 97}]},
            }],
            f"/commits/{HEAD}/check-runs": {"total_count": 2, "check_runs": [
                {"id": index, "name": name, "app": {"id": app}, "head_sha": HEAD, "check_suite": {"id": 33},
                 "status": "completed" if self.ready else "queued", "conclusion": "success" if self.ready else None}
                for index, (name, app) in enumerate([("classic", 66), ("inherited", 97)], 1)
            ]},
            f"/commits/{HEAD}/statuses": [],
            run: {"id": ATTEMPT.run_id, "run_attempt": ATTEMPT.attempt, "head_sha": HEAD,
                  "status": "completed", "conclusion": "success", "updated_at": "2027-01-01T00:00:00Z",
                  "repository": repo},
            run + "/jobs": {"total_count": 1, "jobs": [{
                "id": 12, "run_id": ATTEMPT.run_id, "head_sha": HEAD, "status": "completed",
                "name": "build", "conclusion": "success",
            }]},
        }[path]


def test_same_pr_grant_renews_while_parked_without_an_admin_persona():
    provider = Provider()
    with provider.open() as (grant, first):
        saved = grant.binding()
        assert saved == {
            "host": "github.com", "principal_kind": "github_app_installation", "issuer": "managed-reader",
            "repository": REPO.name, "repository_id": 101, "app_id": 41, "installation_id": 73,
            "permissions": PR_GRANT.permission_map(),
        }
        assert collect_pr_checks(PR, first) is None
    before = len(provider.requests)
    provider.now += 60
    provider.ready = True
    with provider.open(expected=saved) as (grant, second):
        assert grant.binding() == saved
        result = collect_pr_checks(PR, second)
        second.require_current()
    assert result["state"] == "checks_passed" and result["evaluated_sha"] == HEAD
    assert {(row["name"], row["app_id"]) for row in result["required"]} == {("classic", 66), ("inherited", 97)}
    assert provider.issued == 2
    calls = provider.requests[before:]
    assert calls and all(auth != "Bearer installation-fixture-1" for _, _, auth in calls)
    assert not any(path in ("/user", PREFIX) for _, path, _ in provider.requests)
    with pytest.raises(WatchAccessRefused):
        first.require_current()


def test_permission_revocation_blocks_reuse_even_with_same_installation_and_membership():
    provider = Provider()
    with provider.open() as (grant, proof):
        saved = grant.binding()
    before = len(provider.requests)
    del provider.permissions["administration"]
    with pytest.raises(WatchAccessRefused), provider.open(expected=saved):
        pytest.fail("unchanged membership does not prove current permissions")
    assert provider.requests[before:] == [("GET", f"{PREFIX}/installation", "Bearer app-fixture")]
    with pytest.raises(WatchAccessRefused):
        proof.require_current()
    provider.permissions = PR_GRANT.permission_map()
    with provider.open(expected=saved) as (_, proof):
        proof.require_current()
    assert provider.issued == 1  # cached mint reused only after current coverage returned


@pytest.mark.parametrize("change", ["old_binding", "local_revoke", "app", "installation", "suspension", "repo_id", "extra_repo", "write", "extra_permission"])
def test_changed_or_unproved_grant_is_held(change):
    provider = Provider()
    saved = PR_GRANT.binding()
    if change == "old_binding":
        saved = {"locator": "env:ZETA_WATCH_GITHUB_TOKEN", "credential_id": "old-fingerprint"}
    elif change == "local_revoke":
        provider.current = False
    elif change == "app":
        provider.installation["app_id"] = 42
    elif change == "installation":
        provider.installation["id"] = 74
    elif change == "suspension":
        provider.installation["suspended_at"] = "2027-01-01T00:00:00Z"
    elif change == "repo_id":
        provider.repositories[0]["id"] = 102
    elif change == "extra_repo":
        provider.repositories.append({"id": 102, "full_name": "acme/other"})
    elif change == "write":
        provider.effective["checks"] = "write"
    else:
        provider.effective["actions"] = "read"
    with pytest.raises(WatchAccessRefused), provider.open(expected=saved):
        pytest.fail("an unproved installation must not yield a reader")
    assert not any(path.startswith(f"{PREFIX}/pulls/") for _, path, _ in provider.requests)


def test_owner_and_explicit_issuer_are_required_even_with_configured_opaque_token(monkeypatch):
    monkeypatch.setenv("ZETA_WATCH_GITHUB_TOKEN", "not-a-real-credential")
    with pytest.raises(WatchAccessRefused), github_authority(REPO, host_owner=True, selector=PR):
        pytest.fail("the process environment cannot provide watch credentials")
    provider = Provider()
    with pytest.raises(WatchAccessRefused), github_authority(REPO, host_owner=False, issuer=provider.issuer, selector=PR):
        pytest.fail("only a host owner has watch authority")
    assert provider.requests == []


def test_unexpected_cached_bearer_rejection_does_not_trigger_an_inline_mint():
    provider = Provider()
    with provider.open() as (grant, _):
        saved = grant.binding()
    provider.reject_membership = True
    before = len(provider.requests)
    with pytest.raises(WatchAccessRefused), provider.open(expected=saved):
        pytest.fail("revoked bearer must not authorize reading evidence")
    assert [method for method, _, _ in provider.requests[before:]] == ["GET", "GET"]
    assert provider.issued == 1


@pytest.mark.parametrize("invalid_policy", ["classic_404", "truncated_rules"])
def test_incomplete_policy_has_typed_status_and_cannot_fetch_a_run(invalid_policy):
    provider = Provider()
    provider.force_classic_404 = invalid_policy == "classic_404"
    provider.next_rules_page = invalid_policy == "truncated_rules"
    with provider.open() as (_, read):
        with pytest.raises(RequiredContextsUnknown) as unknown:
            collect_pr_checks(PR, read)
        assert unknown.value.status == "required_contexts_unknown"
        with pytest.raises(EvidenceUnavailable):
            read(f"{PREFIX}/actions/runs/7/attempts/2")
    assert not any("/actions/" in path for _, path, _ in provider.requests)


def test_run_uses_its_separate_grant_and_scopes_reads_to_the_exact_attempt():
    provider = Provider(RUN_GRANT)
    with pytest.raises(WatchAccessRefused), provider.open():
        pytest.fail("actions authority cannot be used for pinned PR checks")
    with provider.open(selector=ATTEMPT) as (_, read):
        with pytest.raises(EvidenceUnavailable):
            read(f"{PREFIX}/actions/runs/7/attempts/1")
        result = collect_run_attempt(ATTEMPT, read)
    assert (result["run_id"], result["attempt"], result["head_sha"]) == (7, 2, HEAD)
    assert all("/actions/" not in path or path.startswith(f"{PREFIX}/actions/runs/7/attempts/2")
               for _, path, _ in provider.requests)


def test_redirect_is_single_call_and_suppresses_httpcore_header_logs(caplog):
    caplog.set_level(logging.DEBUG)
    caplog.set_level(logging.DEBUG, logger="httpcore.http11")
    location = "https://redirect.invalid/watch?token=synthetic-location-literal"
    cookie = "watch_session=synthetic-cookie-literal; HttpOnly"
    headers = {"Location": location, "Set-Cookie": cookie}
    calls = []

    def handle(request):
        calls.append(request)
        # Match httpcore's DEBUG header trace on raw responses.
        logging.getLogger("httpcore.http11").debug("receive_response_headers.complete headers=%r", headers)
        return httpx.Response(302, headers=headers)

    with GitHubREST.open(httpx.MockTransport(handle), lambda: 0.0, lambda: 0.0) as rest, pytest.raises(
        EvidenceUnavailable,
    ) as caught:
        rest.request(f"{PREFIX}/pulls/17", "bearer-fixture", 10.0)
    logging.getLogger("httpcore.http11").debug("outside-private-io")

    assert len(calls) == 1
    assert location not in caplog.text and cookie not in caplog.text
    assert "synthetic-location-literal" not in caplog.text and "synthetic-cookie-literal" not in caplog.text
    assert "Location" not in caplog.text and "Set-Cookie" not in caplog.text
    assert location not in str(caught.value) and cookie not in str(caught.value)
    assert caught.value.__cause__ is None and caught.value.__suppress_context__
    assert "outside-private-io" in caplog.text


@pytest.mark.parametrize("status", [401, 403])
def test_proof_auth_rejection_invalidates_shared_mint_without_inline_retry(status):
    provider = Provider()
    with provider.open() as (grant, proof_closed):
        saved = grant.binding()
    with provider.open(expected=saved) as (_, proof_a), provider.open(expected=saved) as (_, proof_b):
        assert provider.issued == 1
        provider.revoked_bearers.add("installation-fixture-1")
        provider.reject_status = status
        before = len(provider.requests)
        with pytest.raises(WatchAccessRefused):
            proof_a(f"{PREFIX}/pulls/17")
        assert provider.requests[before:] == [("GET", f"{PREFIX}/pulls/17", "Bearer installation-fixture-1")]
        assert provider.issued == 1
        with pytest.raises(WatchAccessRefused):
            proof_a.require_current()
        with pytest.raises(WatchAccessRefused):
            proof_b.require_current()
        with pytest.raises(WatchAccessRefused):
            proof_closed.require_current()
        after = len(provider.requests)
        with pytest.raises(WatchAccessRefused):
            proof_b(f"{PREFIX}/pulls/17")
        assert len(provider.requests) == after
    with provider.open(expected=saved) as (_, proof_next):
        proof_next.require_current()
        assert proof_next(f"{PREFIX}/pulls/17")["number"] == 17
    assert provider.issued == 2


def test_cached_bearer_rejection_during_verify_evicts_mint_for_next_open():
    provider = Provider()
    with provider.open() as (grant, proof_a):
        saved = grant.binding()
    provider.revoked_bearers.add("installation-fixture-1")
    before = len(provider.requests)
    with pytest.raises(WatchAccessRefused), provider.open(expected=saved):
        pytest.fail("revoked cached bearer must not open a reader")
    assert [method for method, _, _ in provider.requests[before:]] == ["GET", "GET"]
    assert provider.issued == 1
    with pytest.raises(WatchAccessRefused):
        proof_a.require_current()
    with provider.open(expected=saved) as (_, proof_b):
        proof_b.require_current()
        assert proof_b(f"{PREFIX}/pulls/17")["number"] == 17
    assert provider.issued == 2


def test_stale_mint_rejection_does_not_revoke_successor_mint_or_installation():
    provider = Provider()
    with provider.open() as (grant, proof_0):
        saved = grant.binding()
        in_flight = threading.Event()
        release = threading.Event()
        captured: list[Exception] = []
        stale_proof = []

        def hold_first(request):
            if request.headers["authorization"] == "Bearer installation-fixture-1" and not in_flight.is_set():
                in_flight.set()
                assert release.wait(hang_guard())
                return httpx.Response(401)
            return None

        provider.on_evidence = hold_first

        def run_stale():
            with provider.open(expected=saved) as (_, proof_1):
                stale_proof.append(proof_1)
                try:
                    proof_1(f"{PREFIX}/pulls/17")
                except (WatchAccessRefused, EvidenceUnavailable) as exc:
                    captured.append(exc)

        worker = threading.Thread(target=run_stale)
        worker.start()
        try:
            assert in_flight.wait(hang_guard())
            assert provider.issued == 1
            provider.revoked_bearers.add("installation-fixture-1")
            with pytest.raises(WatchAccessRefused):
                proof_0(f"{PREFIX}/pulls/17")
            assert provider.issued == 1
            with provider.open(expected=saved) as (_, proof_2):
                assert provider.issued == 2
                release.set()
                worker.join(hang_guard())
                assert not worker.is_alive()
                assert len(captured) == 1 and isinstance(captured[0], WatchAccessRefused)
                proof_2.require_current()
                assert proof_2(f"{PREFIX}/pulls/17")["number"] == 17
                with provider.open(expected=saved) as (_, proof_3):
                    proof_3.require_current()
                assert provider.issued == 2
        finally:
            release.set()
            worker.join(hang_guard())
    with pytest.raises(WatchAccessRefused):
        proof_0.require_current()
    with pytest.raises(WatchAccessRefused):
        stale_proof[0].require_current()


def test_non_auth_error_only_invalidates_its_own_proof_not_shared_mint():
    provider = Provider()
    with provider.open() as (grant, proof_a):
        saved = grant.binding()
        with provider.open(expected=saved) as (_, proof_b):
            responses = iter([
                httpx.Response(500),
                None,
                httpx.Response(403, headers={"X-RateLimit-Remaining": "0", "X-RateLimit-Reset": "1800000120"}),
            ])
            provider.on_evidence = lambda _request: next(responses, None)
            with pytest.raises(EvidenceUnavailable):
                proof_a(f"{PREFIX}/pulls/17")
            with pytest.raises(WatchAccessRefused):
                proof_a.require_current()
            proof_b.require_current()
            assert proof_b(f"{PREFIX}/pulls/17")["number"] == 17
            with pytest.raises(RateLimited):
                proof_b(f"{PREFIX}/pulls/17")
            proof_b.require_current()
    with provider.open(expected=saved) as (_, proof_c):
        proof_c.require_current()
    assert provider.issued == 1


def test_r5_grant_through_the_real_host_factory_signs_reuses_and_fences(tmp_path):
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    home, _ = write_watch_home(tmp_path, key=key)
    owner, _ = root_owner(home, tmp_path)
    provider = Provider()
    provider.now = time.time()
    signed = []

    def respond(request):
        if request.url.path in (f"{PREFIX}/installation", "/app/installations/73/access_tokens"):
            header, claims, signature = request.headers["authorization"].removeprefix("Bearer ").split(".")
            pad = lambda part: base64.urlsafe_b64decode(part + "=" * (-len(part) % 4))
            key.public_key().verify(pad(signature), f"{header}.{claims}".encode(), padding.PKCS1v15(), hashes.SHA256())
            signed.append(json.loads(pad(claims))["iss"])
            request.headers["authorization"] = "Bearer app-fixture"
        return provider.respond(request)

    effects = host_watch_effects(
        load_settings(home=home).settings, DeploymentGate.tui(home, interactive=True),
        transport=httpx.MockTransport(respond),
    )
    assert effects is not None
    with effects.open(owner, PR) as (grant, first):
        saved = grant.binding()
        assert saved == {**PR_GRANT.binding(), "issuer": ISSUER}
        assert collect_pr_checks(PR, first) is None
    provider.ready = True
    with effects.open(owner, PR, expected=saved) as (_, second):
        result = collect_pr_checks(PR, second)
        os.chmod(home, 0o755)
        with pytest.raises(WatchAccessRefused):
            second.require_current()
    assert result["state"] == "checks_passed" and result["evaluated_sha"] == HEAD
    # Each gate re-proves the installation with a fresh app JWT; the live mint is reused.
    assert provider.issued == 1 and len(signed) == 3 and set(signed) == {"41"}
    assert effects.resolve(owner, PR) is None
    with pytest.raises(WatchAccessRefused), effects.open(owner, PR, expected=saved):
        pytest.fail("a lost gate term must hold the grant")
