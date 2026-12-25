"""Tests for hidden input reader, invite/message codecs, join.lock, and relay join protocol (slice-7B PR 2)."""

from __future__ import annotations

import asyncio
import json
import os
import pty
import select
import signal
import subprocess
import sys
import time
from collections.abc import Awaitable, Callable
from datetime import timedelta
from pathlib import Path

import httpx
import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from tests.support.fake_relay import ORIGIN, FakeRelay
from tests.support.owned import await_or_fail, hang_guard
from tests.test_authority_policy import NOW, b64, make_trust, public
from tests.test_autonomy_source import SOURCE, write_source
from tests.test_mesh_issuance import ThrowawaySEAdapter
from zeta.authority import (
    AuthorityPolicy,
    AuthorityRefusal,
    AutonomySource,
    already_joined,
    join_lock,
    run_invite,
    run_join,
    setup_root,
)
from zeta.authority import issuance as iss
from zeta.authority import join as j
from zeta.authority import join_wire as jw
from zeta.authority import root_authorization as r
from zeta.authority import wire as w
from zeta.cli import mesh as mesh_cli
from zeta.mesh_status import device_key
from zeta.relay.client import RelayClient, exchange_enrollment
from zeta.relay.credential import Credential, save_credential
from zeta.storage_format import advance

STATUS_GRANT_SOURCE = (
    SOURCE.replace("revision = 2", "revision = 1")
    + '\n[[grants]]\ncapability = "status.publish"\nprojects = ["*"]\nmachines = ["*"]\nconditions = []\n'
)
STATUS_GRANT_REV2_SOURCE = (
    SOURCE
    + '\n[[grants]]\ncapability = "status.publish"\nprojects = ["*"]\nmachines = ["*"]\nconditions = []\n'
)


def _setup_authority_sync(tmp_path: Path, *, with_grant: bool = True):
    tmp_path.mkdir(parents=True, exist_ok=True)
    home = tmp_path / "authority"
    advance(home, expected_epoch=0, target_epoch=35)
    src = STATUS_GRANT_SOURCE if with_grant else SOURCE.replace("revision = 2", "revision = 1")
    write_source(home, src.encode())
    recovery = Ed25519PrivateKey.generate()
    rec_file = tmp_path / "recovery.pub"
    rec_file.write_text(b64(public(recovery)))
    clock = make_trust(tmp_path / "clock-donor", epoch=35).clock
    clock.now = NOW
    policy = AuthorityPolicy(home, clock=clock)
    adapter = ThrowawaySEAdapter()
    setup_root(policy, rec_file, adapter_factory=lambda: adapter)
    adapter.signs.clear()
    return home, clock, policy, adapter


async def _setup_authority(tmp_path: Path, relay: FakeRelay, *, slug: str = "laptop", with_grant: bool = True):
    home, clock, policy, adapter = await asyncio.to_thread(_setup_authority_sync, tmp_path, with_grant=with_grant)
    token = relay.issue_token()
    cred = await exchange_enrollment(ORIGIN, slug, token, transport=relay.transport)
    save_credential(home, cred)
    return home, clock, policy, adapter, cred


def _setup_device_home(tmp_path: Path, name: str = "device") -> tuple[Path, AuthorityPolicy]:
    tmp_path.mkdir(parents=True, exist_ok=True)
    home = tmp_path / name
    advance(home, expected_epoch=0, target_epoch=35)
    clock = make_trust(tmp_path / f"{name}-clock", epoch=35).clock
    clock.now = NOW
    return home, AuthorityPolicy(home, clock=clock)


async def _fast_sleep(_seconds: float) -> None:
    await asyncio.sleep(0)


def _confirm_when(check: Callable[[str], bool]) -> Callable[[str], Awaitable[bool]]:
    async def confirm(prompt: str) -> bool:
        return await asyncio.to_thread(check, prompt)

    return confirm


def _read_available(fd: int, timeout: float = 0.2) -> bytes:
    chunks = bytearray()
    while True:
        rlist, _, _ = select.select([fd], [], [], timeout)
        if not rlist:
            break
        try:
            data = os.read(fd, 4096)
        except OSError:
            break
        if not data:
            break
        chunks.extend(data)
        timeout = 0.05
    return bytes(chunks)


_PTY_CHILD_SCRIPT = r"""
import asyncio, json, sys, termios
from pathlib import Path
from zeta.authority import AuthorityRefusal

case, result_path = sys.argv[1], sys.argv[2]


def run():
    if case == "cli_join":
        # The real CLI path: `zeta mesh join` with no device.json prompts for the invite.
        from zeta.cli.main import main
        return main(["mesh", "join"])
    if case == "cli_confirm":
        # The real authority protocol awaiting the CLI's pairing confirm, as `zeta mesh invite` runs it.
        from tests.test_mesh_join import pairing_confirm_scenario
        return asyncio.run(pairing_confirm_scenario(Path(sys.argv[3])))
    from zeta.cli._hidden_input import read_hidden_input
    return read_hidden_input("PROMPT> ")


stdin_fd = sys.stdin.fileno()
before = termios.tcgetattr(stdin_fd)
status = "ok"
value = ""
try:
    returned = run()
    value = returned if isinstance(returned, str) else ""
except AuthorityRefusal as exc:
    status = f"refusal:{exc.code}"
except KeyboardInterrupt:
    status = "sigint"
after = termios.tcgetattr(stdin_fd)
with open(result_path, "w", encoding="utf-8") as out:
    json.dump({"status": status, "length": len(value), "value": value, "attrs_equal": before == after}, out)
"""


async def pairing_confirm_scenario(tmp_path: Path) -> None:
    """Invite and device on one fake relay; the authority waits on `zeta mesh invite`'s confirm prompt."""
    relay = FakeRelay()
    _, _, auth_policy, adapter, _ = await _setup_authority(tmp_path, relay)
    _, dev_policy = _setup_device_home(tmp_path)
    invite_box: list[str] = []
    invite_ready = asyncio.Event()

    async def device() -> None:
        await await_or_fail(invite_ready.wait(), what="invite emitted")
        await run_join(dev_policy, invite=invite_box[0], emit_pairing_code=lambda _: None, transport=relay.transport)

    # Ends only by the parent's Ctrl-C; the guard bounds a child the parent failed to stop.
    await await_or_fail(asyncio.gather(
        run_invite(
            auth_policy,
            device_id="mini",
            project_id="zeta",
            status_recipient="front/zeta/door",
            relay_token=relay.issue_token(),
            emit_invite=lambda text: (invite_box.append(text), invite_ready.set()),
            confirm=mesh_cli._confirm_pairing,
            adapter_factory=lambda: adapter,
            transport=relay.transport,
        ),
        device(),
    ), timeout=60, what="pairing confirm scenario")


def _run_pty_case(
    tmp_path: Path, case: str, action: str, payload: bytes = b"", *, prompt: bytes = b"PROMPT> ",
) -> tuple[int, bytes, dict]:
    result_path = tmp_path / f"pty-{case}-{action}.json"
    master_fd, slave_fd = pty.openpty()
    proc = subprocess.Popen(
        [sys.executable, "-c", _PTY_CHILD_SCRIPT, case, str(result_path), str(tmp_path / f"{case}-homes")],
        stdin=slave_fd,
        stdout=slave_fd,
        stderr=slave_fd,
        close_fds=True,
        start_new_session=True,
        cwd=Path(__file__).resolve().parents[1],
        env={**os.environ, "ZETA_HOME": str(tmp_path / "device")},
    )
    os.close(slave_fd)
    master_output = bytearray()
    try:
        # The prompt is written after the reader set its terminal mode.
        deadline = time.monotonic() + hang_guard()
        while prompt not in master_output and proc.poll() is None and time.monotonic() < deadline:
            master_output.extend(_read_available(master_fd, timeout=0.05))
        assert prompt in master_output, f"child did not prompt; got {master_output!r}"

        if action == "submit":
            for i in range(0, len(payload), 256):
                os.write(master_fd, payload[i:i + 256])
            os.write(master_fd, b"\r")
        elif action == "overflow":
            for i in range(0, len(payload), 256):
                os.write(master_fd, payload[i:i + 256])
        elif action == "sigint":
            os.write(master_fd, b"partial-secret")
            os.kill(proc.pid, signal.SIGINT)

        deadline = time.monotonic() + hang_guard()
        while proc.poll() is None and time.monotonic() < deadline:
            master_output.extend(_read_available(master_fd, timeout=0.05))
        rc = proc.poll()
        assert rc is not None, f"{case}: the prompt did not end after one {action}; got {master_output!r}"
        master_output.extend(_read_available(master_fd, timeout=0.05))
        return rc, bytes(master_output), json.loads(result_path.read_bytes())
    finally:
        os.close(master_fd)
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=hang_guard())


@pytest.mark.platform
def test_hidden_input_pty_long_paste_no_echo_cap_and_sigint(tmp_path: Path) -> None:
    # 1150-byte invite past Darwin PC_MAX_CANON (1024), pasted in 256-byte chunks, ending in \r.
    invite_bytes = b"zeta-invite-1." + (b"A" * (1150 - len("zeta-invite-1.")))
    assert len(invite_bytes) == 1150
    exit_code, master_out, child = _run_pty_case(tmp_path, "reader", "submit", invite_bytes)
    assert exit_code == 0
    assert child == {"status": "ok", "length": 1150, "value": invite_bytes.decode(), "attrs_equal": True}
    # No invite byte echoed back on the master.
    assert b"zeta-invite-1." not in master_out
    assert b"AAAA" not in master_out

    # 2049 bytes gives invite_too_large and restores termios attrs.
    exit_code, master_out, child = _run_pty_case(tmp_path, "reader", "overflow", b"B" * 2049)
    assert exit_code == 0
    assert child["status"] == "refusal:invite_too_large"
    assert child["attrs_equal"] is True
    assert b"BBBB" not in master_out


@pytest.mark.platform
def test_one_ctrl_c_ends_join_and_invite_prompts_with_terminal_restored(tmp_path: Path) -> None:
    # `zeta mesh join`: one Ctrl-C during the hidden invite prompt exits and restores echo and canonical mode.
    _setup_device_home(tmp_path)
    _, master_out, child = _run_pty_case(tmp_path, "cli_join", "sigint", prompt=b"paste invite: ")
    assert child["status"] == "sigint"
    assert child["attrs_equal"] is True
    assert b"partial-secret" not in master_out

    # `zeta mesh invite`: one Ctrl-C at the pairing confirm, while the relay wait runs, exits.
    _, _, child = _run_pty_case(tmp_path, "cli_confirm", "sigint", prompt=b"[y/N] ")
    assert child["status"] == "sigint"
    assert child["attrs_equal"] is True


def test_invite_codec_refuses_extra_keys_size_and_prefix() -> None:
    payload = {
        "v": 1,
        "invite_id": "a" * 32,
        "secret": b64(b"k" * 32),
        "expires_at": w.ts(NOW + timedelta(minutes=10)),
        "relay_origin": ORIGIN,
        "relay_token": b64(b"t" * 32),
        "device_id": "mini",
        "project_id": "zeta",
        "authority_address": "laptop/mesh/authority",
        "operator_root_key_id": w.sha(b"op"),
        "recovery_root_key_id": w.sha(b"rec"),
        "policy_id": "local-policy",
        "policy_revision": 1,
        "policy_digest": w.sha(b"pol"),
    }
    encoded = jw.encode_invite(payload)
    assert jw.decode_invite(encoded) == payload

    # Wrong prefix.
    with pytest.raises(AuthorityRefusal, match="^invalid_schema$"):
        jw.decode_invite("zeta-invite-2." + encoded.removeprefix(jw.INVITE_PREFIX))

    # Over 2048 bytes.
    with pytest.raises(AuthorityRefusal, match="^invite_too_large$"):
        jw.decode_invite(jw.INVITE_PREFIX + "A" * 2040)

    # Extra key.
    extra = jw.INVITE_PREFIX + b64(w.canonical({**payload, "extra": 1}))
    with pytest.raises(AuthorityRefusal, match="^invalid_schema$"):
        jw.decode_invite(extra)

    # Non-canonical JSON (spaces).
    non_canonical = jw.INVITE_PREFIX + b64(json.dumps(payload, sort_keys=True).encode("utf-8"))
    with pytest.raises(AuthorityRefusal, match="^invalid_schema$"):
        jw.decode_invite(non_canonical)


def test_pairing_code_deterministic_and_differs_per_key() -> None:
    secret = b"s" * 32
    pub1 = b64(public(Ed25519PrivateKey.generate()))
    pub2 = b64(public(Ed25519PrivateKey.generate()))
    code1 = jw.compute_pairing_code(
        secret, invite_id="a" * 32, device_id="mini", device_public_key=pub1, sender_address="mini/zeta/join",
    )
    code1_again = jw.compute_pairing_code(
        secret, invite_id="a" * 32, device_id="mini", device_public_key=pub1, sender_address="mini/zeta/join",
    )
    code2 = jw.compute_pairing_code(
        secret, invite_id="a" * 32, device_id="mini", device_public_key=pub2, sender_address="mini/zeta/join",
    )
    assert code1 == code1_again
    assert len(code1) == 14 and code1[4] == "-" and code1[9] == "-"
    assert code1 != code2


@pytest.mark.platform
def test_join_lock_blocks_concurrent_invite_join_and_activate_without_reentry_flock(tmp_path: Path) -> None:
    relay = FakeRelay()
    auth_home, clock, auth_policy, adapter = _setup_authority_sync(tmp_path)
    dev_home, dev_policy = _setup_device_home(tmp_path)

    # Second invite or autonomy activate while join.lock is held gets join_in_progress.
    with join_lock(auth_home) as held:
        with pytest.raises(AuthorityRefusal, match="^join_in_progress$"), join_lock(auth_home):
            pass
        with pytest.raises(AuthorityRefusal, match="^join_in_progress$"):
            asyncio.run(run_invite(
                auth_policy,
                device_id="mini",
                project_id="zeta",
                status_recipient="front/zeta/door",
                emit_invite=lambda _: None,
                confirm=_confirm_when(lambda _: True),
                adapter_factory=lambda: adapter,
                transport=relay.transport,
            ))
        write_source(auth_home, STATUS_GRANT_REV2_SOURCE.encode())
        with pytest.raises(AuthorityRefusal, match="^join_in_progress$"):
            AutonomySource(auth_policy, clock=clock, adapter_factory=lambda: adapter).activate(
                auth_policy.inspect().state_revision,
            )
        # Passing held_lock reuses the held lock (review note m3: no second flock in same process).
        res = AutonomySource(auth_policy, clock=clock, adapter_factory=lambda: adapter).activate(
            auth_policy.inspect().state_revision, held_lock=held,
        )
        assert res.projection.policy_revision == 2

    # Second join on device home gets join_in_progress.
    with join_lock(dev_home), pytest.raises(AuthorityRefusal, match="^join_in_progress$"):
        asyncio.run(run_join(
            dev_policy,
            invite="",
            emit_pairing_code=lambda _: None,
            transport=relay.transport,
        ))


@pytest.mark.asyncio
async def test_invite_preconditions_grant_and_issuer_head_match_m6(tmp_path: Path) -> None:
    relay = FakeRelay()
    # Missing status.publish grant -> status_grant_missing.
    _, _, no_grant_policy, adapter, _ = await _setup_authority(tmp_path / "ng", relay, slug="ng-auth", with_grant=False)
    with pytest.raises(AuthorityRefusal, match="^status_grant_missing$"):
        await await_or_fail(run_invite(
                no_grant_policy,
                device_id="mini",
                project_id="zeta",
                status_recipient="front/zeta/door",
                emit_invite=lambda _: None,
                confirm=_confirm_when(lambda _: True),
                adapter_factory=lambda: adapter,
                transport=relay.transport,
        ), what="run invite")

    # Review note m6: cached issuer.json policy digest != policy_head -> issuer_unavailable.
    auth_home, _, policy, adapter2, _ = await _setup_authority(tmp_path / "m6", relay, slug="m6-auth", with_grant=True)
    iss.prune_policies_to_head(auth_home, head_digest=w.sha(b"stale"), now=NOW)
    with pytest.raises(AuthorityRefusal, match="^issuer_unavailable$"):
        await await_or_fail(run_invite(
                policy,
                device_id="mini",
                project_id="zeta",
                status_recipient="front/zeta/door",
                emit_invite=lambda _: None,
                confirm=_confirm_when(lambda _: True),
                adapter_factory=lambda: adapter2,
                transport=relay.transport,
        ), what="run invite")


@pytest.mark.asyncio
async def test_end_to_end_join_and_renew_m5_and_already_joined(tmp_path: Path) -> None:
    relay = FakeRelay()
    _, _, auth_policy, adapter, _ = await _setup_authority(tmp_path, relay)
    dev_home, dev_policy = _setup_device_home(tmp_path)

    invite_ready = asyncio.Event()
    invite_box: list[str] = []
    device_codes: list[str] = []
    authority_prompts: list[str] = []
    token = relay.issue_token()

    def emit_invite(text: str) -> None:
        invite_box.append(text)
        invite_ready.set()

    def confirm(prompt: str) -> bool:
        authority_prompts.append(prompt)
        return device_codes[0] in prompt

    async def device_task():
        await await_or_fail(invite_ready.wait(), what="invite emitted")
        return await run_join(
            dev_policy,
            invite=invite_box[0],
            emit_pairing_code=device_codes.append,
            transport=relay.transport,
            retry_delays=(0.005,),
            sleep=_fast_sleep,
        )

    inv_res, join_res = await await_or_fail(
        asyncio.gather(
            run_invite(
                auth_policy,
                device_id="mini",
                project_id="zeta",
                status_recipient="front/zeta/door",
                relay_token=token,
                emit_invite=emit_invite,
                confirm=_confirm_when(confirm),
                adapter_factory=lambda: adapter,
                transport=relay.transport,
                retry_delays=(0.005,),
                sleep=_fast_sleep,
            ),
            device_task(),
        ),
        what="end-to-end join",
    )

    assert not inv_res.resent
    assert not join_res.already_joined
    assert join_res.enrolled_relay
    assert join_res.certificate_id == inv_res.certificate_id
    assert join_res.device_id == "mini" and join_res.project_id == "zeta"
    assert len(device_codes) == 1 and device_codes[0] in authority_prompts[0]
    assert adapter.signs == ["certificate"]

    cfg = device_key.read_device_config(dev_home)
    assert cfg == {
        "version": 1,
        "device_id": "mini",
        "project_id": "zeta",
        "certificate_id": join_res.certificate_id,
        "status_recipient": "front/zeta/door",
        "authority_address": "laptop/mesh/authority",
    }
    _, signer = device_key.configured_device_signer(dev_home, 35)
    assert signer is not None and signer.key_id == join_res.subject_key_id and signer.healthy()

    # Plain join rerun sees valid device.json, so the CLI asks for NO invite.
    rerun = await asyncio.to_thread(already_joined, dev_policy)
    assert rerun is not None
    assert rerun.already_joined is True
    assert rerun.certificate_id == join_res.certificate_id

    # Renew (--renew): uses pending key, derives device relay session from pending key_id (m5),
    # reuses existing relay credential (no token needed), installs new cert, promotes pending -> current.
    invite2_ready = asyncio.Event()
    invite2_box: list[str] = []
    codes2: list[str] = []
    seen_join_sessions: list[str] = []
    real_handle = relay.handle

    async def spy_handle(request: httpx.Request) -> httpx.Response:
        if request.method == "POST" and request.url.path == "/relay/api/join":
            body = json.loads(request.content)
            if body.get("name") == "join":
                seen_join_sessions.append(body["session_id"])
        return await real_handle(request)

    spy_transport = httpx.MockTransport(spy_handle)

    async def device_renew():
        await await_or_fail(invite2_ready.wait(), what="renew invite emitted")
        return await run_join(
            dev_policy,
            renew=True,
            invite=invite2_box[0],
            emit_pairing_code=codes2.append,
            transport=spy_transport,
            retry_delays=(0.005,),
            sleep=_fast_sleep,
        )

    inv2, join2 = await await_or_fail(
        asyncio.gather(
            run_invite(
                auth_policy,
                device_id="mini",
                project_id="zeta",
                emit_invite=lambda text: (invite2_box.append(text), invite2_ready.set()),
                confirm=_confirm_when(lambda p: codes2[0] in p),
                adapter_factory=lambda: adapter,
                transport=spy_transport,
                retry_delays=(0.005,),
                sleep=_fast_sleep,
            ),
            device_renew(),
        ),
        what="renew join",
    )
    assert join2.certificate_id != join_res.certificate_id
    assert join2.subject_key_id != join_res.subject_key_id
    assert join2.enrolled_relay is False
    # Review note m5: session id came from the CSR's key id (the pending key).
    assert seen_join_sessions == [jw.device_relay_session_id(join2.subject_key_id)]
    assert inv2.status_recipient == "front/zeta/door"
    stored_key = json.loads(device_key.device_key_path(dev_home).read_bytes())
    assert stored_key["pending"] is None


@pytest.mark.asyncio
async def test_head_moved_before_send_gives_policy_changed(tmp_path: Path) -> None:
    relay = FakeRelay()
    _, clock, auth_policy, adapter, _ = await _setup_authority(tmp_path, relay)
    _, dev_policy = _setup_device_home(tmp_path)

    invite_ready = asyncio.Event()
    invite_box: list[str] = []
    token = relay.issue_token()

    def confirm_and_move_head(_prompt: str) -> bool:
        # Simulate an external policy head update before send (like an offline restore or serve RPC).
        prep = auth_policy.prepare_policy_activation()
        tbs = {
            **auth_policy.prepare_device_issuance().active_policy,
            "revision": prep.policy_revision + 1,
            "previous_policy_digest": prep.policy_digest,
            "issued_at": w.ts(clock()),
        }
        proof = adapter.sign(prep.operator_root, r.expectation("policy", tbs))
        auth_policy.activate_policy({"tbs": tbs, "root_proof": proof}, prep.expected_state_revision)
        return True

    async def device_task():
        await await_or_fail(invite_ready.wait(), what="policy_changed invite")
        with pytest.raises(AuthorityRefusal, match="^policy_changed$"):
            await await_or_fail(run_join(
                    dev_policy,
                    invite=invite_box[0],
                    emit_pairing_code=lambda _: None,
                    transport=relay.transport,
                    retry_delays=(0.005,),
                    sleep=_fast_sleep,
            ), what="run join")

    with pytest.raises(AuthorityRefusal, match="^policy_changed$"):
        await await_or_fail(
            asyncio.gather(
                run_invite(
                    auth_policy,
                    device_id="mini",
                    project_id="zeta",
                    status_recipient="front/zeta/door",
                    relay_token=token,
                    emit_invite=lambda t: (invite_box.append(t), invite_ready.set()),
                    confirm=_confirm_when(confirm_and_move_head),
                    adapter_factory=lambda: adapter,
                    transport=relay.transport,
                    retry_delays=(0.005,),
                    sleep=_fast_sleep,
                ),
                device_task(),
            ),
            what="policy_changed flow",
        )


@pytest.mark.asyncio
async def test_stale_message_not_acked_past_replies_and_device_restart_mid_wait(tmp_path: Path) -> None:
    relay = FakeRelay()
    _, _, auth_policy, adapter, auth_cred = await _setup_authority(tmp_path, relay)
    dev_home, dev_policy = _setup_device_home(tmp_path)

    # Pre-enroll device so we can queue a stale message onto its deterministic cursor first.
    dev_cred = await exchange_enrollment(ORIGIN, "mini", relay.issue_token(), transport=relay.transport)
    save_credential(dev_home, dev_cred)
    pub = device_key.ensure_device_key(dev_home, "mini")
    dev_sid = jw.device_relay_session_id(pub.key_id)

    async with RelayClient(dev_cred, transport=relay.transport) as dc, RelayClient(auth_cred, transport=relay.transport) as ac:
        dj = await dc.join("zeta", dev_sid, "join")
        op_key_id = (await asyncio.to_thread(auth_policy.prepare_device_issuance)).operator_key_id
        aj = await ac.join("mesh", jw.authority_relay_session_id(op_key_id), "authority")
        # Queue a stale message (unknown invite_id) on the device cursor.
        stale_body = jw.encode_refusal_reply(b"x" * 32, invite_id="0" * 32, reason="expired")
        await ac.send(aj, "1" * 32, "mini/zeta/join", "info", jw.TITLE_REFUSAL, stale_body)
        await ac.leave(aj)
        await dc.leave(dj)

    invite_ready = asyncio.Event()
    invite_box: list[str] = []

    class SimulatedCrash(RuntimeError):
        pass

    async def crashing_device():
        await await_or_fail(invite_ready.wait(), what="crashing device invite")
        with pytest.raises(SimulatedCrash):
            await await_or_fail(run_join(
                    dev_policy,
                    invite=invite_box[0],
                    emit_pairing_code=lambda _: None,
                    transport=relay.transport,
                    retry_delays=(0.005,),
                    sleep=_fast_sleep,
                    before_install=lambda: (_ for _ in ()).throw(SimulatedCrash("crash before install/ack")),
            ), what="run join")

    inv_res, _ = await await_or_fail(
        asyncio.gather(
            run_invite(
                auth_policy,
                device_id="mini",
                project_id="zeta",
                status_recipient="front/zeta/door",
                emit_invite=lambda t: (invite_box.append(t), invite_ready.set()),
                confirm=_confirm_when(lambda _: True),
                adapter_factory=lambda: adapter,
                transport=relay.transport,
                retry_delays=(0.005,),
                sleep=_fast_sleep,
            ),
            crashing_device(),
        ),
        what="stale message and device crash",
    )

    # Authority has exited; stale message + both replies are still unacked on the device cursor.
    assert device_key.read_device_config(dev_home) is None
    assert not any(v > 0 for k, v in relay._acked.items() if k[1] == "mini/zeta/join")

    # Device restarts with the SAME invite, rejoins the SAME deterministic cursor, and completes!
    recovered = await await_or_fail(run_join(
            dev_policy,
            invite=invite_box[0],
            emit_pairing_code=lambda _: None,
            transport=relay.transport,
            retry_delays=(0.005,),
            sleep=_fast_sleep,
    ), what="run join")
    assert recovered.certificate_id == inv_res.certificate_id
    assert device_key.read_device_config(dev_home) is not None
    # Cumulative ack now covers the stale message and both replies.
    assert any(v >= 3 for k, v in relay._acked.items() if k[1] == "mini/zeta/join")


@pytest.mark.asyncio
async def test_csr_mac_and_sender_mismatch_ignored_until_valid_csr(tmp_path: Path) -> None:
    relay = FakeRelay()
    _, _, auth_policy, adapter, _ = await _setup_authority(tmp_path, relay)
    dev_home, dev_policy = _setup_device_home(tmp_path)

    # Enroll rogue machine and real device.
    rogue_cred = await exchange_enrollment(ORIGIN, "rogue", relay.issue_token(), transport=relay.transport)
    dev_cred = await exchange_enrollment(ORIGIN, "mini", relay.issue_token(), transport=relay.transport)
    save_credential(dev_home, dev_cred)

    invite_ready = asyncio.Event()
    invite_box: list[str] = []
    stream_open = asyncio.Event()
    seen_prompts: list[str] = []

    async def send_bad_then_good():
        await await_or_fail(invite_ready.wait(), what="bad-csr invite")
        await await_or_fail(stream_open.wait(), what="authority stream open")
        invite = jw.decode_invite(invite_box[0])
        secret_key = w.binary(invite["secret"], 32)
        rogue_pub = b64(public(Ed25519PrivateKey.generate()))

        # 1) Wrong sender address (rogue/zeta/join) even with valid MAC for mini/zeta/join -> ignored.
        async with RelayClient(rogue_cred, transport=relay.transport) as rc:
            rj = await rc.join("zeta", "a" * 32, "join")
            bad_sender_csr = jw.encode_csr(
                secret_key,
                invite_id=invite["invite_id"],
                device_id="mini",
                project_id="zeta",
                device_public_key=rogue_pub,
                sender_address="mini/zeta/join",
                renew=False,
            )
            await rc.send(rj, "b" * 32, invite["authority_address"], "info", jw.TITLE_CSR, bad_sender_csr)
            await rc.leave(rj)

        # 2) Right sender (mini/zeta/join) with wrong MAC (different K) -> ignored.
        async with RelayClient(dev_cred, transport=relay.transport) as dc:
            dj = await dc.join("zeta", "c" * 32, "join")
            bad_mac_csr = jw.encode_csr(
                b"z" * 32,
                invite_id=invite["invite_id"],
                device_id="mini",
                project_id="zeta",
                device_public_key=rogue_pub,
                sender_address="mini/zeta/join",
                renew=False,
            )
            await dc.send(dj, "d" * 32, invite["authority_address"], "info", jw.TITLE_CSR, bad_mac_csr)
            await dc.leave(dj)

        for _ in range(5):
            await asyncio.sleep(0)
        assert not seen_prompts, "authority must not prompt on invalid sender or bad MAC"

        # 3) Real device joins and succeeds.
        return await run_join(
            dev_policy,
            invite=invite_box[0],
            emit_pairing_code=lambda _: None,
            transport=relay.transport,
            retry_delays=(0.005,),
            sleep=_fast_sleep,
        )

    inv_res, join_res = await await_or_fail(
        asyncio.gather(
            run_invite(
                auth_policy,
                device_id="mini",
                project_id="zeta",
                status_recipient="front/zeta/door",
                emit_invite=lambda t: (invite_box.append(t), invite_ready.set()),
                confirm=_confirm_when(lambda p: (seen_prompts.append(p), True)[1]),
                adapter_factory=lambda: adapter,
                transport=relay.transport,
                retry_delays=(0.005,),
                sleep=_fast_sleep,
                on_stream_open=stream_open.set,
            ),
            send_bad_then_good(),
        ),
        what="bad CSR then valid CSR",
    )
    assert len(seen_prompts) == 1
    assert join_res.certificate_id == inv_res.certificate_id


@pytest.mark.asyncio
async def test_reply_with_old_policy_pin_mismatch_refused(tmp_path: Path) -> None:
    relay = FakeRelay()
    auth_home, clock, auth_policy, adapter, auth_cred = await _setup_authority(tmp_path, relay)
    dev_home, dev_policy = _setup_device_home(tmp_path)

    # Save rev-1 rooted policy, then activate rev 2 so invite pins rev 2.
    def _activate_rev2():
        rev1_d = auth_policy.prepare_device_issuance().policy_head_digest
        rev1_p = iss.read_issuer(auth_home)["policies"][rev1_d]
        write_source(auth_home, STATUS_GRANT_REV2_SOURCE.encode())
        AutonomySource(auth_policy, clock=clock, adapter_factory=lambda: adapter).activate(
            auth_policy.inspect().state_revision,
        )
        return rev1_d, rev1_p, auth_policy.prepare_device_issuance()

    rev1_digest, rev1_policy, snap2 = await asyncio.to_thread(_activate_rev2)
    assert snap2.policy_revision == 2

    secret = b"k" * 32
    invite_id = "f" * 32
    invite_str = jw.encode_invite({
        "v": 1,
        "invite_id": invite_id,
        "secret": b64(secret),
        "expires_at": w.ts(NOW + timedelta(minutes=10)),
        "relay_origin": ORIGIN,
        "relay_token": None,
        "device_id": "mini",
        "project_id": "zeta",
        "authority_address": "laptop/mesh/authority",
        "operator_root_key_id": snap2.operator_key_id,
        "recovery_root_key_id": snap2.recovery_key_id,
        "policy_id": snap2.policy_id,
        "policy_revision": snap2.policy_revision,
        "policy_digest": snap2.policy_head_digest,
    })

    dev_cred = await exchange_enrollment(ORIGIN, "mini", relay.issue_token(), transport=relay.transport)
    save_credential(dev_home, dev_cred)
    pub = device_key.ensure_device_key(dev_home, "mini")
    dev_sid = jw.device_relay_session_id(pub.key_id)

    # Queue old rev-1 policy on the device cursor (even with a valid MAC).
    async with RelayClient(dev_cred, transport=relay.transport) as dc, RelayClient(auth_cred, transport=relay.transport) as ac:
        dj = await dc.join("zeta", dev_sid, "join")
        aj = await ac.join("mesh", jw.authority_relay_session_id(snap2.operator_key_id), "authority")
        old_policy_body = jw.encode_policy_reply(secret, invite_id=invite_id, rooted_policy=rev1_policy)
        await ac.send(aj, jw.policy_message_id(invite_id, rev1_digest), "mini/zeta/join", "info", jw.TITLE_POLICY, old_policy_body)
        await dc.leave(dj)

        # The authority stays joined, so the device's CSR is accepted and the device reads the old reply.
        with pytest.raises(AuthorityRefusal, match="^pin_mismatch$"):
            await await_or_fail(run_join(
                dev_policy,
                invite=invite_str,
                emit_pairing_code=lambda _: None,
                transport=relay.transport,
                retry_delays=(0.005,),
                sleep=_fast_sleep,
            ), what="run join")
        await ac.leave(aj)
    assert device_key.read_device_config(dev_home) is None


@pytest.mark.asyncio
async def test_authority_retries_recipient_not_joined(tmp_path: Path) -> None:
    relay = FakeRelay()
    _, _, auth_policy, adapter, _ = await _setup_authority(tmp_path, relay)
    dev_home, dev_policy = _setup_device_home(tmp_path)

    dev_cred = await exchange_enrollment(ORIGIN, "mini", relay.issue_token(), transport=relay.transport)
    save_credential(dev_home, dev_cred)
    pub = device_key.ensure_device_key(dev_home, "mini")
    dev_sid = jw.device_relay_session_id(pub.key_id)

    invite_ready = asyncio.Event()
    invite_box: list[str] = []
    send_not_joined_count = 0
    real_handle = relay.handle

    async def flaky_handle(request: httpx.Request) -> httpx.Response:
        nonlocal send_not_joined_count
        if request.method == "POST" and request.url.path == "/relay/api/send":
            body = json.loads(request.content)
            if body.get("title") == jw.TITLE_POLICY and send_not_joined_count < 2:
                send_not_joined_count += 1
                return httpx.Response(409, json={"code": "recipient_not_joined"})
        return await real_handle(request)

    flaky_transport = httpx.MockTransport(flaky_handle)

    async def device_task():
        await await_or_fail(invite_ready.wait(), what="retry invite")
        return await run_join(
            dev_policy,
            invite=invite_box[0],
            emit_pairing_code=lambda _: None,
            transport=flaky_transport,
            retry_delays=(0.005,),
            sleep=_fast_sleep,
        )

    inv_res, join_res = await await_or_fail(
        asyncio.gather(
            run_invite(
                auth_policy,
                device_id="mini",
                project_id="zeta",
                status_recipient="front/zeta/door",
                emit_invite=lambda t: (invite_box.append(t), invite_ready.set()),
                confirm=_confirm_when(lambda _: True),
                adapter_factory=lambda: adapter,
                transport=flaky_transport,
                retry_delays=(0.005,),
                sleep=_fast_sleep,
            ),
            device_task(),
        ),
        what="authority retries recipient_not_joined",
    )
    assert send_not_joined_count == 2
    assert join_res.certificate_id == inv_res.certificate_id
    assert dev_sid == jw.device_relay_session_id(join_res.subject_key_id)


@pytest.mark.asyncio
async def test_device_csr_send_401_rejoins_and_retries_with_the_new_join(tmp_path: Path) -> None:
    relay = FakeRelay()
    _, _, auth_policy, adapter, _ = await _setup_authority(tmp_path, relay)
    _, dev_policy = _setup_device_home(tmp_path)
    token = relay.issue_token()
    invite_ready = asyncio.Event()
    invite_box: list[str] = []
    csr_bearers: list[str] = []
    device_joins = 0
    real_handle = relay.handle

    async def expiring_handle(request: httpx.Request) -> httpx.Response:
        nonlocal device_joins
        if request.method == "POST" and request.url.path == "/relay/api/join":
            device_joins += json.loads(request.content).get("name") == "join"
        is_send = request.method == "POST" and request.url.path == "/relay/api/send"
        if is_send and json.loads(request.content).get("title") == jw.TITLE_CSR:
            csr_bearers.append(request.headers["Authorization"])
            if len(csr_bearers) == 1:
                return httpx.Response(401, json={"code": "unauthorized"})
        return await real_handle(request)

    transport = httpx.MockTransport(expiring_handle)

    async def device_task():
        await await_or_fail(invite_ready.wait(), what="401 invite")
        return await run_join(
            dev_policy,
            invite=invite_box[0],
            emit_pairing_code=lambda _: None,
            transport=transport,
            retry_delays=(0.005,),
            sleep=_fast_sleep,
        )

    inv_res, join_res = await await_or_fail(
        asyncio.gather(
            run_invite(
                auth_policy,
                device_id="mini",
                project_id="zeta",
                status_recipient="front/zeta/door",
                relay_token=token,
                emit_invite=lambda t: (invite_box.append(t), invite_ready.set()),
                confirm=_confirm_when(lambda _: True),
                adapter_factory=lambda: adapter,
                transport=transport,
                retry_delays=(0.005,),
                sleep=_fast_sleep,
            ),
            device_task(),
        ),
        what="CSR send after a 401",
    )
    assert join_res.certificate_id == inv_res.certificate_id
    assert device_joins == 2
    assert len(csr_bearers) == 2 and csr_bearers[0] != csr_bearers[1]


@pytest.mark.asyncio
async def test_existing_credential_skips_enroll_leaves_token_unused_and_refuses_mismatch(tmp_path: Path) -> None:
    relay = FakeRelay()
    _, _, auth_policy, adapter, _ = await _setup_authority(tmp_path, relay)
    dev_home, dev_policy = _setup_device_home(tmp_path)

    existing_cred = await exchange_enrollment(ORIGIN, "mini", relay.issue_token(), transport=relay.transport)
    save_credential(dev_home, existing_cred)
    unused_token = relay.issue_token()

    invite_ready = asyncio.Event()
    invite_box: list[str] = []

    async def device_task():
        await await_or_fail(invite_ready.wait(), what="existing credential invite")
        return await run_join(
            dev_policy,
            invite=invite_box[0],
            emit_pairing_code=lambda _: None,
            transport=relay.transport,
            retry_delays=(0.005,),
            sleep=_fast_sleep,
        )

    _, join_res = await await_or_fail(
        asyncio.gather(
            run_invite(
                auth_policy,
                device_id="mini",
                project_id="zeta",
                status_recipient="front/zeta/door",
                relay_token=unused_token,
                emit_invite=lambda t: (invite_box.append(t), invite_ready.set()),
                confirm=_confirm_when(lambda _: True),
                adapter_factory=lambda: adapter,
                transport=relay.transport,
                retry_delays=(0.005,),
                sleep=_fast_sleep,
            ),
            device_task(),
        ),
        what="existing credential reuse",
    )
    assert join_res.enrolled_relay is False
    assert unused_token in relay._tokens

    # Slug mismatch refused.
    wrong_slug_home, wrong_slug_policy = _setup_device_home(tmp_path, "wrong-slug")
    save_credential(wrong_slug_home, Credential(ORIGIN, "a" * 32, "other-slug", "b" * 32))
    with pytest.raises(AuthorityRefusal, match="^relay_credential_mismatch$"):
        await await_or_fail(run_join(
                wrong_slug_policy,
                invite=invite_box[0],
                emit_pairing_code=lambda _: None,
                transport=relay.transport,
        ), what="run join")

    # Origin mismatch refused.
    wrong_origin_home, wrong_origin_policy = _setup_device_home(tmp_path, "wrong-origin")
    save_credential(wrong_origin_home, Credential("https://other.example.test", "a" * 32, "mini", "b" * 32))
    with pytest.raises(AuthorityRefusal, match="^relay_credential_mismatch$"):
        await await_or_fail(run_join(
                wrong_origin_policy,
                invite=invite_box[0],
                emit_pairing_code=lambda _: None,
                transport=relay.transport,
        ), what="run join")


@pytest.mark.asyncio
async def test_enroll_401_prints_stolen_invite_warning(tmp_path: Path) -> None:
    relay = FakeRelay()
    _, _, auth_policy, _, _ = await _setup_authority(tmp_path, relay)
    _, dev_policy = _setup_device_home(tmp_path)

    snap = await asyncio.to_thread(auth_policy.prepare_device_issuance)
    # Token already consumed by a thief before the real device runs join.
    stolen_token = relay.issue_token()
    await exchange_enrollment(ORIGIN, "thief-machine", stolen_token, transport=relay.transport)

    invite_str = jw.encode_invite({
        "v": 1,
        "invite_id": "e" * 32,
        "secret": b64(b"k" * 32),
        "expires_at": w.ts(NOW + timedelta(minutes=10)),
        "relay_origin": ORIGIN,
        "relay_token": stolen_token,
        "device_id": "mini",
        "project_id": "zeta",
        "authority_address": "laptop/mesh/authority",
        "operator_root_key_id": snap.operator_key_id,
        "recovery_root_key_id": snap.recovery_key_id,
        "policy_id": snap.policy_id,
        "policy_revision": snap.policy_revision,
        "policy_digest": snap.policy_head_digest,
    })

    warnings: list[str] = []
    with pytest.raises(AuthorityRefusal, match="^invite_already_used$"):
        await await_or_fail(run_join(
                dev_policy,
                invite=invite_str,
                emit_pairing_code=lambda _: None,
                emit_warning=warnings.append,
                transport=relay.transport,
        ), what="run join")
    assert warnings == [j.STOLEN_INVITE_WARNING]
