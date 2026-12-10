"""The one provider OAuth callback validator and its one-shot slot."""

from __future__ import annotations

import pytest

from tests.support.owned import await_or_fail
from zeta.core import login_callback
from zeta.core.login_callback import (
    AuthorizationCode,
    CallbackContract,
    CallbackSlot,
    LoginError,
    Rejected,
    SubmitOutcome,
    validate_callback,
)

STATE = "STATE-CANARY-41c9"
CODE = "CODE-CANARY-9e02"
CLAUDE = CallbackContract("localhost", 53692, "/callback", STATE)
CODEX = CallbackContract("localhost", 1455, "/auth/callback", STATE)
BASE = "http://localhost:53692/callback"


@pytest.mark.parametrize(
    ("contract", "url"),
    [
        (CLAUDE, f"{BASE}?code={CODE}&state={STATE}"),
        (
            CODEX,
            (
                f"http://localhost:1455/auth/callback?code={CODE}"
                f"&scope=openid+profile+email+offline_access&state={STATE}"
            ),
        ),
        (CLAUDE, f"{BASE}?code={CODE}&state={STATE}&iss=https%3A%2F%2Fauth.example"),
    ],
    ids=["claude", "codex_with_scope", "with_iss"],
)
def test_validator_accepts_provider_callback(contract: CallbackContract, url: str) -> None:
    assert validate_callback(contract, url) == AuthorizationCode(CODE, STATE)


_OK = f"code={CODE}&state={STATE}"


@pytest.mark.parametrize(
    "url",
    [
        pytest.param(f"{BASE}?{_OK}#frag", id="fragment"),
        pytest.param(f"{BASE}?{_OK}#", id="empty_fragment"),
        pytest.param(f"http://user@localhost:53692/callback?{_OK}", id="userinfo"),
        pytest.param(f"https://localhost:53692/callback?{_OK}", id="https"),
        pytest.param(f"HTTP://localhost:53692/callback?{_OK}", id="uppercase_scheme"),
        pytest.param(f"http://127.0.0.1:53692/callback?{_OK}", id="ip_host"),
        pytest.param(f"http://example.com:53692/callback?{_OK}", id="other_host"),
        pytest.param(f"http://localhost.:53692/callback?{_OK}", id="trailing_dot_host"),
        pytest.param(f"http://localhost:53693/callback?{_OK}", id="wrong_port"),
        pytest.param(f"http://localhost/callback?{_OK}", id="no_port"),
        pytest.param(f"http://localhost:53692/other?{_OK}", id="wrong_path"),
        pytest.param(f"http://localhost:53692/callback/?{_OK}", id="trailing_slash"),
        pytest.param(f"http://localhost:53692/callback;x=1?{_OK}", id="path_params"),
        pytest.param(f"http://localhost:53692/x/../callback?{_OK}", id="dot_segment"),
        pytest.param(BASE, id="no_query"),
        pytest.param(CODE, id="bare_code"),
        pytest.param(f"{BASE}?{_OK}&state={STATE}", id="duplicate_state"),
        pytest.param(f"{BASE}?{_OK}&%63ode=other", id="duplicate_code"),
        pytest.param(f"{BASE}?{_OK}&foo=1", id="extra_field"),
        pytest.param(f"{BASE}?code=%ZZ&state={STATE}", id="bad_escape_zz"),
        pytest.param(f"{BASE}?code=ab%4&state={STATE}", id="short_escape"),
        pytest.param(f"{BASE}?code=caf\u00e9&state={STATE}", id="non_ascii"),
        pytest.param(f"{BASE}?code=a b&state={STATE}", id="space"),
        pytest.param(f"{BASE}?code=a%0Ab&state={STATE}", id="encoded_control"),
        pytest.param(f"{BASE}?code=&state={STATE}", id="empty_code"),
        pytest.param(f"{BASE}?code=+abc+&state={STATE}", id="padded_code"),
        pytest.param(f"{BASE}?{_OK}&error=access_denied", id="code_and_error"),
        pytest.param(f"{BASE}?code={CODE}", id="missing_state"),
        pytest.param(f"{BASE}?error=access_denied", id="error_without_state"),
        pytest.param(f"{BASE}?{_OK}&scope=" + "x" * 4096, id="too_long_4097"),
    ],
)
def test_validator_rejects(url: str) -> None:
    assert validate_callback(CLAUDE, url) is Rejected.MALFORMED


def test_validator_length_limit_is_4096_characters() -> None:
    prefix = f"{BASE}?{_OK}&scope="
    at_limit = prefix + "x" * (4096 - len(prefix))
    assert validate_callback(CLAUDE, at_limit) == AuthorizationCode(CODE, STATE)
    assert validate_callback(CLAUDE, at_limit + "x") is Rejected.MALFORMED


def test_validator_state_mismatch_uses_constant_time_compare(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[bytes, bytes]] = []
    real = login_callback.hmac.compare_digest

    def recorded(left: bytes, right: bytes) -> bool:
        calls.append((left, right))
        return real(left, right)

    monkeypatch.setattr(login_callback.hmac, "compare_digest", recorded)
    assert validate_callback(CLAUDE, f"{BASE}?code={CODE}&state=other") is Rejected.STATE_MISMATCH
    assert calls == [(b"other", STATE.encode())]


@pytest.mark.parametrize(
    "url",
    [
        "http://localhost:[",
        "http://localhost:99999",
        f"{BASE}?code={CODE}&state=\ud800",
        f"{BASE}?code={CODE}%ff&state={STATE}",
        f"{BASE}?&&code={CODE}&state={STATE}",
        f"{BASE}?code={CODE}&state={STATE}&error_description=x",
        f"{BASE}?error=e&error_description={CODE}&state={STATE}",
        "",
        None,
    ],
)
def test_validator_never_raises_or_repeats_input(url: object) -> None:
    result = validate_callback(CLAUDE, url)  # type: ignore[arg-type]
    assert isinstance(result, (Rejected, LoginError)), result
    for text in (repr(result), str(result), repr(CLAUDE)):
        assert CODE not in text and STATE not in text, text
    assert repr(AuthorizationCode(CODE, STATE)).count("CANARY") == 0


def test_provider_error_text_is_fixed() -> None:
    canary = "DESCRIPTION-CANARY-55d1"
    result = validate_callback(
        CLAUDE,
        f"{BASE}?error=access_denied_{canary}&error_description={canary}"
        f"&error_uri=https%3A%2F%2F{canary}&state={STATE}",
    )
    assert isinstance(result, LoginError)
    assert str(result) == "OAuth provider declined authorization"
    assert canary not in repr(result) and result.__cause__ is None and result.__context__ is None


@pytest.mark.asyncio
async def test_slot_accepts_once() -> None:
    slot = CallbackSlot()
    try:
        assert slot.offer(f"{BASE}?{_OK}") is SubmitOutcome.NOT_OPEN
        slot.open(CLAUDE)
        assert slot.offer(f"{BASE}?code={CODE}&state=wrong") is Rejected.STATE_MISMATCH
        assert slot.offer(f"{BASE}?{_OK}") is SubmitOutcome.ACCEPTED
        assert slot.offer(f"{BASE}?code=second&state={STATE}") is SubmitOutcome.ALREADY_SUBMITTED
        assert await await_or_fail(slot.wait(), what="slot delivers the code") == AuthorizationCode(CODE, STATE)
    finally:
        slot.close()


@pytest.mark.asyncio
async def test_slot_refuses_second_offer_even_if_invalid() -> None:
    slot = CallbackSlot()
    try:
        slot.open(CLAUDE)
        assert slot.offer(f"{BASE}?error=access_denied&state={STATE}") is SubmitOutcome.DECLINED
        assert slot.offer("not a url") is SubmitOutcome.ALREADY_SUBMITTED
        with pytest.raises(LoginError, match="declined"):
            await await_or_fail(slot.wait(), what="slot delivers the provider error")
    finally:
        slot.close()


@pytest.mark.asyncio
async def test_slot_close_erases_pending_state() -> None:
    for accept_first in (False, True):
        slot = CallbackSlot()
        slot.open(CLAUDE)
        if accept_first:
            assert slot.offer(f"{BASE}?{_OK}") is SubmitOutcome.ACCEPTED
        slot.close()
        assert slot.offer(f"{BASE}?{_OK}") is SubmitOutcome.NOT_OPEN
        held = repr(slot) + repr(vars(slot))
        assert CODE not in held and STATE not in held, held
        assert all(value is None for key, value in vars(slot).items() if key != "_closed")
        with pytest.raises(RuntimeError):
            slot.open(CLAUDE)
