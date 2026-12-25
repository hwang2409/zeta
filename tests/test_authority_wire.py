from datetime import UTC, datetime, timedelta

import pytest

from zeta.authority import wire


@pytest.mark.parametrize(("kind", "expected"), [
    ("certificate", "2087b40728c669e6d3e9a229173626659e943dc4f3b1d38b37540beeb8920795"),
    ("policy", "2935cad41602b1aae4861f12375cd385f925a3af9280273277f166cc93a9ffc1"),
    ("envelope", "b88ce0c5d71a252a80187b4bfcaf58c51b997fd770bbd8a562b27a716f0c36d6"),
])
def test_canonical_domain_vectors(kind, expected):
    assert wire.object_digest(kind, wire.decode(b' { "version" : 1 }\n')) == f"sha256:{expected}"


@pytest.mark.parametrize("raw", [
    b'{"tbs":{"x":0,"x":1}}', b'{"tbs":{"x":1.0}}', b'{"tbs":{"x":NaN}}',
    b'{"tbs":{"x":-1}}', b'{"tbs":{"x":9223372036854775808}}',
    b'{"tbs":{"x":"\xff"}}', b'{"tbs":{"x":"\\ud800"}}', {"tbs": {"x": 1.0}},
])
def test_non_json_or_noncanonical_scalars_refuse(raw):
    with pytest.raises(wire.AuthorityRefusal, match="^invalid_schema$"):
        wire.decode(raw)


@pytest.mark.parametrize("bad", ["2026-02-29T00:00:00.000000Z", "2026-01-01T00:00:60.000000Z",
                                 "2026-01-01T00:00:00Z", "2026-01-01T00:00:00.000000+00:00"])
def test_timestamp_rejects_noncanonical_or_invalid_values(bad):
    with pytest.raises(wire.AuthorityRefusal, match="^invalid_schema$"):
        wire.timestamp(bad)


def test_base64_requires_zero_padding_bits():
    assert wire.binary("A" * 43, 32) == bytes(32)
    with pytest.raises(wire.AuthorityRefusal, match="^invalid_schema$"):
        wire.binary("A" * 42 + "B", 32)


def test_remote_skew_includes_start_but_excludes_end_boundary():
    now = datetime(2026, 1, 1, tzinfo=UTC)
    allowance = timedelta(seconds=120)
    tick = timedelta(microseconds=1)
    wire.valid_at((now + allowance, None), now)
    with pytest.raises(wire.AuthorityRefusal, match="^outside_validity$"):
        wire.valid_at((now + allowance + tick, None), now)
    wire.valid_at((now - 2 * allowance, now - allowance + tick), now)
    with pytest.raises(wire.AuthorityRefusal, match="^outside_validity$"):
        wire.valid_at((now - 2 * allowance, now - allowance), now)


@pytest.mark.parametrize("updates", [
    {"principal": "operator", "capability": "repo.force_push",
     "target": {"device_id": "receiver", "project_id": "example", "session_id": None, "attention_id": None}},
    {"principal": "operator", "capability": "storage.advance",
     "target": {"device_id": "receiver", "project_id": None, "session_id": None, "attention_id": None}},
    {"principal": "operator", "capability": "credential.grant",
     "target": {"device_id": "receiver", "project_id": None, "session_id": None, "attention_id": None}},
    {"principal": "operator", "capability": "session.create",
     "target": {"device_id": "receiver", "project_id": "example", "session_id": None, "attention_id": None}},
    {"principal": "operator", "capability": "attention.reply",
     "target": {"device_id": "receiver", "project_id": "example", "session_id": None, "attention_id": "0" * 32}},
])
def test_envelope_tbs_rejects_removed_operator_oneshot_paths(updates):
    digest = wire.sha(b"payload")
    row = {
        "version": 1, "operation_id": "op-1",
        "issued_at": "2026-01-01T00:00:00.000000Z", "expires_at": "2026-01-01T00:01:00.000000Z",
        "issuer_key_id": digest, "certificate_id": digest,
        "principal": "front_door", "authority": "agent_delegated",
        "source": {"class": "front_door_agent", "event_id": "event"},
        "capability": "work.request",
        "target": {"device_id": "receiver", "project_id": "example", "session_id": None, "attention_id": None},
        "policy_id": "local-policy", "policy_revision": 1, "payload_digest": digest,
        **updates,
    }
    with pytest.raises(wire.AuthorityRefusal, match="^invalid_schema$"):
        wire.envelope_tbs(row)
