"""Slice 2a canonical v2 capture, lexical suppression, encrypted staging, and safe storage tests."""

from __future__ import annotations

import asyncio
import collections
import hashlib
import json
import os
import random
import resource
import selectors
import shutil
import signal
import sqlite3
import stat
import subprocess
import sys
import tempfile
import threading
import time
import tracemalloc
import zlib
from collections.abc import Callable, Iterable, Iterator
from contextlib import ExitStack, closing, contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from queue import Queue
from typing import Self

import httpx
import pytest
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from tests.support.capture import SettlingRecorder, durable_terminal, settle
from tests.support.owned import hang_guard
from tests.support.sockets import short_socket_path
from zeta.core.store import ConversationStore
from zeta.protocol.types import Message, MessageRole, TextContent
from zeta.providers import anthropic, codex, ollama
from zeta.session_incarnation import SessionOwner, create_incarnation, current_owner
from zeta.subscription_proxy.responses import InvalidResponses, validated_sse
from zeta.telemetry.attempt_output import _WRITER, AttemptOutput, drain_capture
from zeta.telemetry.capture_client import (
    BytesBodyRef,
    CaptureFacts,
    FrameType,
    encode_frame,
)
from zeta.telemetry.capture_sender import sender_for
from zeta.telemetry.encrypted_stage import (
    CIPHERTEXT_RECORD_BYTES,
    MAX_CANONICAL_COUNTER,
    PLAINTEXT_RECORD_BYTES,
    EncryptedCanonicalStage,
    TransformIntegrityError,
)
from zeta.telemetry.final_body import logical_call_scope
from zeta.telemetry.lexical import REDACTED_SECRET
from zeta.telemetry.metadata import (
    RECORD_BYTES,
    RECORD_STRUCT,
    RecordKind,
    ScalarDecisionCode,
)
from zeta.telemetry.receiver import _schema, capture, content, reader, store
from zeta.telemetry.receiver.capture import CaptureServer
from zeta.telemetry.receiver.paths import MAX_BYTES, database_path
from zeta.telemetry.recorder import ObservationRecorder
from zeta.telemetry.redaction import canonicalize
from zeta.telemetry.spool import (
    SpoolLedger,
    UnsafeSpoolError,
    disable_core_dumps,
    pread_exact,
)

pytestmark = pytest.mark.platform


def _make_owner(home: Path, name: str = "session") -> SessionOwner:
    root = home / "sessions" / name
    root.mkdir(parents=True, exist_ok=True)
    create_incarnation(root)
    owner = current_owner(home, name)
    assert owner is not None
    return owner


def _delete_owner(home: Path, name: str = "session", *, replace: bool = False) -> SessionOwner | None:
    root = home / "sessions" / name
    trash = home / "trash"
    trash.mkdir(exist_ok=True)
    root.rename(trash / f"{name}-{time.time_ns()}")
    if replace:
        return _make_owner(home, name)
    return None


@dataclass
class _CaptureEnv:
    home: Path
    telemetry_dir: Path
    socket_path: Path
    writer: store.Writer
    server: CaptureServer
    owner: SessionOwner
    recorder: ObservationRecorder


@contextmanager
def _capture_env(
    root: Path,
    *,
    max_bytes: int = MAX_BYTES,
    fault_hook: Callable[[str, dict[str, object]], None] | None = None,
    force_tx_spill: bool = False,
    use_default_socket: bool = False,
    seed_db: Callable[[Path], None] | None = None,
    owner_sweep_interval: float = content.SWEEP_INTERVAL_SECONDS,
    worker_failed_after: float = capture.WORKER_FAILED_SECONDS,
):
    if use_default_socket:
        # Short /tmp home ensures default home/telemetry/capture-v2.sock fits macOS 104-byte sun_path.
        short_ctx = tempfile.TemporaryDirectory(prefix="zcap-")
        home = Path(short_ctx.name)
    else:
        short_ctx = None
        home = root / "home"
        home.mkdir(mode=0o700, parents=True, exist_ok=True)

    telemetry_dir = home / "telemetry"
    telemetry_dir.mkdir(mode=0o700, exist_ok=True)
    os.chmod(telemetry_dir, 0o700)
    db_path = database_path(home)
    if seed_db is not None:
        seed_db(db_path)

    owner = _make_owner(home, "session")
    recorder = SettlingRecorder(ObservationRecorder.capture(home, "session"))
    assert recorder is not None
    sock_path = (telemetry_dir / "capture-v2.sock") if use_default_socket else short_socket_path(home, "cap")

    writer = store.Writer(db_path, max_bytes=max_bytes)
    writer.start()
    server = CaptureServer(
        telemetry_dir,
        writer,
        home=home,
        socket_path=sock_path,
        fault_hook=fault_hook,
        force_tx_spill=force_tx_spill,
        owner_sweep_interval=owner_sweep_interval,
        worker_failed_after=worker_failed_after,
    )
    server.start()
    try:
        yield _CaptureEnv(
            home=home,
            telemetry_dir=telemetry_dir,
            socket_path=sock_path,
            writer=writer,
            server=server,
            owner=owner,
            recorder=recorder,
        )
    finally:
        server.close()
        writer.close()
        if short_ctx is not None:
            short_ctx.cleanup()


def _facts(
    wire_bytes: int,
    *,
    media_type: str = "application/json",
    group_id: str = "call-1",
    attempt_ordinal: int = 0,
    kind: str = "provider_attempt",
) -> CaptureFacts:
    return CaptureFacts(
        method="POST",
        endpoint_class="messages",
        media_type=media_type,
        serializer_version="v2",
        wire_bytes=wire_bytes,
        logical_owner_class="session",
        attempt_ordinal=attempt_ordinal,
        group_id=group_id,
        kind=kind,
    )


def _row_counts(home: Path) -> tuple[int, int, int, int]:
    with closing(sqlite3.connect(database_path(home))) as db:
        return tuple(
            db.execute(f"SELECT count(*) FROM {tbl}").fetchone()[0]
            for tbl in ("content_observations", "content_refs", "content_blobs", "content_attempts")
        )


def _blob_versions(home: Path) -> set[int]:
    with closing(sqlite3.connect(database_path(home))) as db:
        return {row[0] for row in db.execute("SELECT representation_version FROM content_blobs")}


def _inspect_no_secret_leak(
    telemetry_dir: Path,
    ledger: SpoolLedger | None,
    forbidden_secrets: tuple[bytes, ...],
    *,
    forbid_redacted_file: bool = False,
) -> None:
    """Inspect every file in ``telemetry_dir`` and every open spool FD for forbidden plaintext/metadata."""
    for entry in telemetry_dir.iterdir():
        info = entry.lstat()
        if stat.S_ISSOCK(info.st_mode):
            continue
        assert stat.S_ISREG(info.st_mode), f"unexpected non-regular file {entry.name}"
        if entry.name.startswith("capture-"):
            assert stat.S_IMODE(info.st_mode) == 0o600, f"spool file {entry.name} mode != 0600"
        if forbid_redacted_file:
            assert not entry.name.startswith("capture-redacted-"), f"redacted spool existed prematurely: {entry.name}"
            assert not entry.name.startswith("capture-compressed-"), f"compressed spool existed prematurely: {entry.name}"
        data = entry.read_bytes()
        for secret in forbidden_secrets:
            assert secret not in data, f"secret {secret!r} leaked into file {entry.name}"
        if entry.name.startswith("capture-meta-"):
            assert len(data) % RECORD_BYTES == 0
            for off in range(0, len(data), RECORD_BYTES):
                kind, arg, _, _, _ = RECORD_STRUCT.unpack_from(data, off)
                assert kind in {int(k) for k in RecordKind}
                assert 0 <= arg <= 6

    if ledger is not None:
        for fd in ledger.active_fds():
            size = os.fstat(fd).st_size
            if size > 0:
                data = pread_exact(fd, size, 0)
                for secret in forbidden_secrets:
                    assert secret not in data, f"secret {secret!r} leaked into open fd {fd}"


def _v2_obj_map(node: object) -> list[tuple[int, str, object]]:
    assert isinstance(node, list) and len(node) == 2 and node[0] == "o"
    return [(int(m[0]), str(m[1]), m[2]) for m in node[1]]


def _assert_zero_spools(env: _CaptureEnv) -> None:
    # The receiver can report a terminal outcome before its handler purges spools.
    assert env.server.wait_idle(timeout=hang_guard(10))
    snap = env.server.ledger.snapshot()
    assert snap["file_count"] == 0, snap
    assert snap["tracked_fd_count"] == 0, snap
    assert snap["spool_bytes"] == 0, snap
    leftovers = [p.name for p in env.telemetry_dir.iterdir() if p.name.startswith("capture-") and p.name != "capture-v2.sock"]
    assert leftovers == [], leftovers


# -- Public table-driven test rows -----------------------------------------------------


@dataclass(frozen=True)
class _BodyCase:
    name: str
    raw: bytes
    media_type: str = "application/json"
    expected_status: str = "available"
    expected_content: object = None
    forbidden_secrets: tuple[bytes, ...] = ()
    chunk_variants: tuple[tuple[int, ...] | int, ...] = (65_536, 1)


_SLACK_JWT_CROSSING = (
    "safe-before "
    + "xoxb-" + "A" * 16 + "-eyJ" + "B" * 10 + "." + "C" * 8 + "." + "D" * 16
    + " safe-after"
)
_JWT_FIRST = "eyJ" + "A" * 128 + "."
_JWT_SECOND = "eyJ" + "B" * 10 + "."
_JWT_TAIL = "." + "D" * 16
_JWT_EARLY = _JWT_FIRST + _JWT_SECOND + "C" * 16 + _JWT_TAIL
_JWT_FALLBACK = _JWT_FIRST + _JWT_SECOND + "C" * 8 + _JWT_TAIL

_BODY_CASES: tuple[_BodyCase, ...] = (
    # 1. Safe corpus (JSON, UTF-8, escapes/surrogates, safe URLs, prose exception, uppercase GHS, marker text)
    _BodyCase(
        name="safe-json-rich",
        raw=(
            '{"utf8":"caf\\u00e9 \\uD83D\\uDE80 日本語",'
            '"url":"https://docs.example.com:443/v2/guide?page=1&sort=asc",'
            '"ipv6":"https://[::1]:8080/health",'
            '"hdr":"Content-Type: application/json\\r\\n  charset=utf-8",'
            '"prose":"sk-learn-alpha-beta-gamma",'
            '"const":"GHS_BUILD_FLAG_12345678901234",'
            '"marker":"[secret omitted]",'
            '"nums":[-0,0,42,-7,1.5],'
            '"flags":[true,false,null]}'
        ).encode(),
        expected_content=[
            "o",
            [
                [0, "utf8", "café 🚀 日本語"],
                [1, "url", "https://docs.example.com:443/v2/guide?page=1&sort=asc"],
                [2, "ipv6", "https://[::1]:8080/health"],
                [3, "hdr", "Content-Type: application/json\r\n  charset=utf-8"],
                [4, "prose", "sk-learn-alpha-beta-gamma"],
                [5, "const", "GHS_BUILD_FLAG_12345678901234"],
                [6, "marker", "[secret omitted]"],
                [7, "nums", ["a", [0, 0, 42, -7, 1.5]]],
                [8, "flags", ["a", [True, False, None]]],
            ],
        ],
        chunk_variants=(65_536, (10, 3, 2, 5, 1, 7), 1),
    ),
    _BodyCase(
        name="invalid-number-under-sensitive-key",
        raw=b'{"password":1e9999,"safe":42}',
        expected_status="content_invalid",
    ),
    _BodyCase(
        name="safe-text-plain",
        raw="hello café 🚀 safe text".encode(),
        media_type="text/plain",
        expected_content="hello café 🚀 safe text",
        chunk_variants=(65_536, (7, 1, 1, 2, 3), 1),
    ),
    _BodyCase(
        name="safe-form-urlencoded",
        raw=b"page=1&note=hello+world%21",
        media_type="application/x-www-form-urlencoded",
        expected_content=["a", [["a", ["page", "1"]], ["a", ["note", "hello world!"]]]],
        chunk_variants=(65_536, (5, 2, 1, 3), 1),
    ),
    _BodyCase(
        name="safe-problem-json",
        raw=b'{"title":"Not Found","status":404}',
        media_type="application/problem+json",
        expected_content=["o", [[0, "title", "Not Found"], [1, "status", 404]]],
    ),
    # 2. Private keys: complete, EOF-terminated, malformed/unclosed open prefix
    _BodyCase(
        name="lex-private-keys",
        raw=json.dumps({
            "keep": "safe-sibling",
            "complete": "-----BEGIN RSA PRIVATE KEY-----\nSECRET-PEM-ONE\n-----END RSA PRIVATE KEY-----",
            "eof": "-----BEGIN PRIVATE KEY-----\nSECRET-PEM-TWO",
            "malformed": "-----BEGIN EC PRIVATE KEY",
        }).encode("utf-8"),
        expected_content=[
            "o",
            [
                [0, "keep", "safe-sibling"],
                [1, "complete", REDACTED_SECRET],
                [2, "eof", REDACTED_SECRET],
                [3, "malformed", REDACTED_SECRET],
            ],
        ],
        forbidden_secrets=(b"SECRET-PEM-ONE", b"SECRET-PEM-TWO"),
        chunk_variants=(65_536, (17, 4, 2, 5, 3), 1),
    ),
    # 3. Headers: diff-prefixed, folded continuation, malformed continuation
    _BodyCase(
        name="lex-headers-folded",
        raw=json.dumps({
            "keep": "safe-sibling",
            "diff": "diff\n+Authorization: Basic SECRET-HDR-1\n after",
            "folded": "X-Api-Key: part1\r\n  SECRET-HDR-2",
            "malformed": "Cookie: sid=SECRET-HDR-3\n\rbroken",
            "safe_hdr": "Content-Type: text/plain\r\n  charset=utf-8",
        }).encode("utf-8"),
        expected_content=[
            "o",
            [
                [0, "keep", "safe-sibling"],
                [1, "diff", REDACTED_SECRET],
                [2, "folded", REDACTED_SECRET],
                [3, "malformed", REDACTED_SECRET],
                [4, "safe_hdr", "Content-Type: text/plain\r\n  charset=utf-8"],
            ],
        ],
        forbidden_secrets=(b"SECRET-HDR-1", b"SECRET-HDR-2", b"SECRET-HDR-3"),
    ),
    # 4. URLs: ordinary & percent userinfo, ordinary & percent fragments, secret query/path, malformed URLs
    _BodyCase(
        name="lex-url-userinfo-ordinary-and-percent",
        raw=json.dumps({
            "keep": "https://safe.example.com/path?ok=1",
            "plain_pair": "https://alice:SECRET-U1@example.com/ok",
            "plain_user": "https://alice@example.com/ok",
            "pct_user": "https://%61%6c%69%63%65:%70%61%73%73@example.com/ok",
            "pct_at": "https://user%40example.com/ok",
        }).encode("utf-8"),
        expected_content=[
            "o",
            [
                [0, "keep", "https://safe.example.com/path?ok=1"],
                [1, "plain_pair", REDACTED_SECRET],
                [2, "plain_user", REDACTED_SECRET],
                [3, "pct_user", REDACTED_SECRET],
                [4, "pct_at", REDACTED_SECRET],
            ],
        ],
        forbidden_secrets=(b"SECRET-U1", b"%61%6c%69%63%65"),
        chunk_variants=(65_536, (12, 2, 1, 2, 1, 3), 1),
    ),
    _BodyCase(
        name="lex-url-fragments-ordinary-and-percent",
        raw=json.dumps({
            "keep": "https://safe.example.com/docs#",
            "ordinary_frag": "https://example.com/ok#ordinary-section",
            "percent_frag": "https://example.com/ok#%73%65%63%74%69%6f%6e",
        }).encode("utf-8"),
        expected_content=[
            "o",
            [
                [0, "keep", "https://safe.example.com/docs#"],
                [1, "ordinary_frag", REDACTED_SECRET],
                [2, "percent_frag", REDACTED_SECRET],
            ],
        ],
        forbidden_secrets=(b"ordinary-section", b"%73%65%63%74%69%6f%6e"),
        chunk_variants=(65_536, (20, 2, 1, 2, 1), 1),
    ),
    _BodyCase(
        name="lex-url-secret-query-path-and-malformed",
        raw=json.dumps({
            "keep": "safe-sibling",
            "q_sens": "https://example.com/ok?client_secret=SECRET-UQ1&ok=1",
            "q_pct_key": "https://example.com/ok?%74%6f%6b%65%6e=SECRET-UQ2",
            "path_pct": "https://example.com/%70%61%73%73%77%6f%72%64%3DSECRET-UP3",
            "q_tok": "https://example.com/ok?q=AKIAIOSFODNN7EXAMPLE",
            "bad_pct": "https://example.com/ok?a=1%ZZ",
            "bad_host": "https://[broken/ok",
            "bad_query": "https://example.com/ok?a=1&noval",
        }).encode("utf-8"),
        expected_content=[
            "o",
            [
                [0, "keep", "safe-sibling"],
                [1, "q_sens", REDACTED_SECRET],
                [2, "q_pct_key", REDACTED_SECRET],
                [3, "path_pct", REDACTED_SECRET],
                [4, "q_tok", REDACTED_SECRET],
                [5, "bad_pct", REDACTED_SECRET],
                [6, "bad_host", REDACTED_SECRET],
                [7, "bad_query", REDACTED_SECRET],
            ],
        ],
        forbidden_secrets=(b"SECRET-UQ1", b"SECRET-UQ2", b"SECRET-UP3", b"AKIAIOSFODNN7EXAMPLE"),
        chunk_variants=(65_536, (18, 2, 1, 2, 1, 3), 1),
    ),
    # 5. Auth, assignments, shared-end _KEY_START witness
    _BodyCase(
        name="lex-auth-assignments-and-shared-end",
        raw=json.dumps({
            "keep": "safe-sibling",
            "basic": "Basic dXNlcjpTRUNSRVQ=",
            "b_val": "Bearer SECRET_BEARER_TOKEN_1234567890",
            "quoted": 'password="SECRET-A1"',
            "single": "api_key='SECRET-A2'",
            "space_key": "api key: SECRET-A3",
            "space_tok": "access token=SECRET-A4",
            "digit_pref": "123_password=SECRET-A5",
            "nested_assign": "normal_key=password=SECRET-A6",
            "shared_end": "password=api_key=secret=SECRET-SENTINEL",
        }).encode("utf-8"),
        expected_content=[
            "o",
            [
                [0, "keep", "safe-sibling"],
                [1, "basic", REDACTED_SECRET],
                [2, "b_val", REDACTED_SECRET],
                [3, "quoted", REDACTED_SECRET],
                [4, "single", REDACTED_SECRET],
                [5, "space_key", REDACTED_SECRET],
                [6, "space_tok", REDACTED_SECRET],
                [7, "digit_pref", REDACTED_SECRET],
                [8, "nested_assign", REDACTED_SECRET],
                [9, "shared_end", REDACTED_SECRET],
            ],
        ],
        forbidden_secrets=(
            b"dXNlcjpTRUNSRVQ=",
            b"SECRET_BEARER_TOKEN_1234567890",
            b"SECRET-A1",
            b"SECRET-A2",
            b"SECRET-A3",
            b"SECRET-A4",
            b"SECRET-A5",
            b"SECRET-A6",
            b"SECRET-SENTINEL",
        ),
    ),
    # 6. All shared tokens + crossing Slack/JWT + later-start JWT fallback + touching/nested boundaries
    _BodyCase(
        name="lex-tokens-crossing-and-later-jwt-fallback",
        raw=json.dumps({
            "keep": "safe-sibling",
            "aws1": "id AKIAIOSFODNN7EXAMPLE end",
            "aws2": "id ASIAIOSFODNN7EXAMPLE end",
            "oai": "sk-1234567890abcdef",
            "ghp": "ghp_1234567890abcdef",
            "gho": "gho_1234567890abcdef",
            "ghpat": "github_pat_1234567890abcdef",
            "slack": "xoxe.xoxb-1234567890123456",
            "jwt": "eyJ0123456789.abcdefgh.0123456789abcdef",
            "crossing": _SLACK_JWT_CROSSING,
            "jwt_early": _JWT_EARLY,
            "jwt_fallback": _JWT_FALLBACK,
            "touching": "AKIAIOSFODNN7EXAMPLE-sk-1234567890abcdef",
            "equal_bound": "password=AKIAIOSFODNN7EXAMPLE",
            "nested": 'password="https://user:SECRET-NEST@host#frag"',
        }).encode(),
        expected_content=[
            "o",
            [
                [0, "keep", "safe-sibling"],
                [1, "aws1", REDACTED_SECRET],
                [2, "aws2", REDACTED_SECRET],
                [3, "oai", REDACTED_SECRET],
                [4, "ghp", REDACTED_SECRET],
                [5, "gho", REDACTED_SECRET],
                [6, "ghpat", REDACTED_SECRET],
                [7, "slack", REDACTED_SECRET],
                [8, "jwt", REDACTED_SECRET],
                [9, "crossing", REDACTED_SECRET],
                [10, "jwt_early", REDACTED_SECRET],
                [11, "jwt_fallback", REDACTED_SECRET],
                [12, "touching", REDACTED_SECRET],
                [13, "equal_bound", REDACTED_SECRET],
                [14, "nested", REDACTED_SECRET],
            ],
        ],
        forbidden_secrets=(
            b"AKIAIOSFODNN7EXAMPLE",
            b"ASIAIOSFODNN7EXAMPLE",
            b"sk-1234567890abcdef",
            b"ghp_1234567890abcdef",
            b"xoxe.xoxb-1234567890123456",
            b"eyJ0123456789",
            b"SECRET-NEST",
        ),
        chunk_variants=(65_536, (30, 5, 3, 2, 1), 1),
    ),
    # 7. Structural families: colliding sensitive keys, {value, ..., name} both orders, pairs, CLI, embedded JSON
    _BodyCase(
        name="struct-colliding-keys-and-named-value-both-orders",
        raw=json.dumps({
            "api_key": "SECRET-K1",
            "password": {"deep": "SECRET-K2"},
            "safe": "retained",
            "forward": {"name": "client_secret", "value": {"inner": "SECRET-NV1"}, "keep": 1},
            "reverse": {"value": {"inner": "SECRET-NV2"}, "keep": 2, "name": "api_key"},
            "reverse_key": {"value": "SECRET-NV3", "keep": 3, "key": "access_token"},
            "safe_named": {"value": "visible", "name": "username"},
        }).encode("utf-8"),
        expected_content=[
            "o",
            [
                [0, REDACTED_SECRET, REDACTED_SECRET],
                [1, REDACTED_SECRET, REDACTED_SECRET],
                [2, "safe", "retained"],
                [3, "forward", ["o", [[0, "name", "client_secret"], [1, "value", REDACTED_SECRET], [2, "keep", 1]]]],
                [4, "reverse", ["o", [[0, "value", REDACTED_SECRET], [1, "keep", 2], [2, "name", "api_key"]]]],
                [5, "reverse_key", ["o", [[0, "value", REDACTED_SECRET], [1, "keep", 3], [2, "key", "access_token"]]]],
                [6, "safe_named", ["o", [[0, "value", "visible"], [1, "name", "username"]]]],
            ],
        ],
        forbidden_secrets=(b"SECRET-K1", b"SECRET-K2", b"SECRET-NV1", b"SECRET-NV2", b"SECRET-NV3"),
    ),
    _BodyCase(
        name="struct-pairs-and-cli",
        raw=json.dumps({
            "pair": ["Authorization", "SECRET-P1"],
            "safe_pair": ["accept", "application/json"],
            "cli_next": ["curl", "--api-token", "SECRET-C1", "safe-arg"],
            "cli_inline": ["curl", "--api-token=SECRET-C2", "safe-arg"],
            "cli_single": ["--headers="],
            "cli_two_pair": ["--headers=", "SECRET-P2"],
            "cli_first_next": ["--token", "SECRET-C3", "after"],
        }).encode("utf-8"),
        expected_content=[
            "o",
            [
                [0, "pair", ["a", ["Authorization", REDACTED_SECRET]]],
                [1, "safe_pair", ["a", ["accept", "application/json"]]],
                [2, "cli_next", ["a", ["curl", "--api-token", REDACTED_SECRET, "safe-arg"]]],
                [3, "cli_inline", ["a", ["curl", REDACTED_SECRET, "safe-arg"]]],
                [4, "cli_single", ["a", [REDACTED_SECRET]]],
                [5, "cli_two_pair", ["a", ["--headers=", REDACTED_SECRET]]],
                [6, "cli_first_next", ["a", ["--token", REDACTED_SECRET, "after"]]],
            ],
        ],
        forbidden_secrets=(b"SECRET-P1", b"SECRET-C1", b"SECRET-C2", b"SECRET-P2", b"SECRET-C3"),
    ),
    _BodyCase(
        name="struct-embedded-json-valid-and-invalid-fallback",
        raw=json.dumps({
            "valid": '  {"value":"SECRET-EMB1","safe":1,"name":"api_key","nested":"{\\"token\\":\\"SECRET-EMB2\\",\\"ok\\":true}"}',
            "invalid_bad": "{not valid json password=SECRET-EMB3",
            "invalid_safe": "{not valid json but safe text",
        }).encode("utf-8"),
        expected_content=[
            "o",
            [
                [
                    0,
                    "valid",
                    json.dumps(
                        [
                            "o",
                            [
                                [0, "value", REDACTED_SECRET],
                                [1, "safe", 1],
                                [2, "name", "api_key"],
                                [
                                    3,
                                    "nested",
                                    json.dumps(
                                        ["o", [[0, REDACTED_SECRET, REDACTED_SECRET], [1, "ok", True]]],
                                        ensure_ascii=False,
                                        separators=(",", ":"),
                                    ),
                                ],
                            ],
                        ],
                        ensure_ascii=False,
                        separators=(",", ":"),
                    ),
                ],
                [1, "invalid_bad", REDACTED_SECRET],
                [2, "invalid_safe", "{not valid json but safe text"],
            ],
        ],
        forbidden_secrets=(b"SECRET-EMB1", b"SECRET-EMB2", b"SECRET-EMB3"),
    ),
    _BodyCase(
        name="struct-form-sensitive",
        raw=b"token=SECRET-F1&safe=ok&note=password%3DSECRET-F2",
        media_type="application/x-www-form-urlencoded",
        expected_content=[
            "a",
            [
                ["a", ["token", REDACTED_SECRET]],
                ["a", ["safe", "ok"]],
                ["a", ["note", REDACTED_SECRET]],
            ],
        ],
        forbidden_secrets=(b"SECRET-F1", b"SECRET-F2"),
    ),
    # 8. Invalid inputs -> content_invalid (NEVER "[content omitted]")
    _BodyCase(
        name="invalid-json-truncated",
        raw=b'{"token":"SECRET-INV1"',
        expected_status="content_invalid",
        forbidden_secrets=(b"SECRET-INV1",),
        chunk_variants=(65_536,),
    ),
    _BodyCase(
        name="invalid-duplicate-keys",
        raw=b'{"a":1,"a":2}',
        expected_status="content_invalid",
        chunk_variants=(65_536,),
    ),
    _BodyCase(
        name="invalid-nonfinite-float",
        raw=b'{"n":1e999999}',
        expected_status="content_invalid",
        chunk_variants=(65_536,),
    ),
    _BodyCase(
        name="invalid-utf8",
        raw=b'{"s":"\xff"}',
        expected_status="content_invalid",
        chunk_variants=(65_536,),
    ),
    _BodyCase(
        name="invalid-form-missing-eq",
        raw=b"a=1&badfield",
        media_type="application/x-www-form-urlencoded",
        expected_status="content_invalid",
        chunk_variants=(65_536,),
    ),
    _BodyCase(
        name="invalid-unsupported-media",
        raw=b"\x00\x01SECRET-BIN",
        media_type="application/octet-stream",
        expected_status="content_invalid",
        forbidden_secrets=(b"SECRET-BIN",),
        chunk_variants=(65_536,),
    ),
)

_LIFECYCLE_SCENARIOS = (
    "tamper-pass1-metadata-assignment",
    "tamper-pass1-metadata-url",
    "tamper-pass1-metadata-embedded-json",
    "tamper-ciphertext-bitflip",
    "tamper-ciphertext-reorder",
    "tamper-ciphertext-duplicate",
    "tamper-ciphertext-truncate",
    "tamper-ciphertext-missing-final",
    "tamper-ciphertext-trailing-bytes",
    "tamper-compressed-output",
    "bounded-compressed-publication",
    "bounded-incompressible-publication",
    "tamper-manifest-before-commit",
    "fault-after-validation-before-finalize",
    "fault-finalize-frame",
    "fault-before-commit-sql",
    "cancel-after-hello",
    "cancel-pass1-chunk",
    "cancel-before-pass2-begin",
    "cancel-pass2-scalar-staged",
    "cancel-pass2-stage-append",
    "cancel-finalize-frame",
    "owner-deleted-pass1",
    "owner-replaced-pass2",
    "owner-replaced-before-commit",
    "purge-resumes-large-blob",
    "crash-subprocess-and-restart-cleanup",
    "duplicate-before-commit",
    "duplicate-after-commit-before-ack",
    "duplicate-after-restart-and-conflict",
    "capacity-refused-over-cap-hello",
    "capacity-latched-during-transform",
    "v1-readable-and-v2-only-writes",
)

_PUBLIC_TABLE: tuple[tuple[str, object], ...] = (
    *((f"body:{c.name}", c) for c in _BODY_CASES),
    *((f"lifecycle:{name}", name) for name in _LIFECYCLE_SCENARIOS),
)


def _run_body_case(tmp_path: Path, case: _BodyCase) -> None:
    with _capture_env(tmp_path, use_default_socket=(case.name == "safe-json-rich")) as env:
        observed_hashes: list[str | None] = []
        observed_contents: list[object] = []
        for idx, variant in enumerate(case.chunk_variants):
            lease = BytesBodyRef(case.raw)
            attempt_id = f"att-{idx}"
            facts = _facts(len(case.raw), media_type=case.media_type, group_id=f"g-{idx}", attempt_ordinal=idx)
            if isinstance(variant, int):
                handle = env.recorder.begin_final_body(
                    env.owner, attempt_id, lease, facts, socket_path=env.socket_path, chunk_size=variant,
                )
            else:
                handle = env.recorder.begin_final_body(
                    env.owner, attempt_id, lease, facts, socket_path=env.socket_path, chunk_sizes=variant,
                )
            outcome = handle.wait(timeout=hang_guard(30))
            assert outcome.status == case.expected_status, (case.name, variant, outcome)
            assert lease.released, "body lease must be released on every terminal path"
            if case.expected_status == "available":
                assert lease.read_passes == 1, f"expected exactly 1 read of body lease (one upload), got {lease.read_passes}"
                assert outcome.representation_version == 2
                assert outcome.redacted_hash is not None
                read_res = reader.observation_content(env.home, env.owner, f"g-{idx}", "provider_attempt", idx)
                assert read_res.status == "available"
                assert read_res.content == case.expected_content
                m_status, manifest = reader.attempt_manifest(env.home, env.owner, attempt_id)
                assert m_status == "available" and manifest is not None
                assert manifest.representation_version == 2
                assert manifest.blob_hash == outcome.redacted_hash
                assert manifest.canonical_bytes == outcome.canonical_bytes
                observed_hashes.append(outcome.redacted_hash)
                observed_contents.append(read_res.content)
            else:
                read_res = reader.observation_content(env.home, env.owner, f"g-{idx}", "provider_attempt", idx)
                assert read_res.status == "unavailable"
                assert read_res.content != "[content omitted]"
            _assert_zero_spools(env)
            _inspect_no_secret_leak(env.telemetry_dir, env.server.ledger, case.forbidden_secrets)

        if case.expected_status == "available":
            # Every chunking variant must produce identical canonical v2 hash and content.
            assert len(set(observed_hashes)) == 1
            for item in observed_contents[1:]:
                assert item == observed_contents[0]
            assert _blob_versions(env.home) == {2}
            assert _row_counts(env.home)[3] == len(case.chunk_variants)
        else:
            assert _row_counts(env.home) == (0, 0, 0, 0)


def _flip_first_scalar_suppress_to_emit(telemetry_dir: Path) -> None:
    meta_files = [p for p in telemetry_dir.iterdir() if p.name.startswith("capture-meta-")]
    assert len(meta_files) == 1
    raw = bytearray(meta_files[0].read_bytes())
    flipped = False
    for off in range(0, len(raw), RECORD_BYTES):
        kind, arg, pid, ppid, step = RECORD_STRUCT.unpack_from(raw, off)
        if kind == RecordKind.SCALAR and arg == ScalarDecisionCode.SUPPRESS:
            RECORD_STRUCT.pack_into(raw, off, kind, int(ScalarDecisionCode.EMIT), pid, ppid, step)
            flipped = True
            break
    assert flipped, "expected a SCALAR SUPPRESS record in pass-1 metadata"
    meta_files[0].write_bytes(bytes(raw))


def _stage_file_path(telemetry_dir: Path) -> Path:
    files = [p for p in telemetry_dir.iterdir() if p.name.startswith("capture-stage-")]
    assert len(files) == 1, f"expected 1 stage file, found {files}"
    return files[0]


def _read_signal_line(proc: subprocess.Popen[str], timeout: float) -> str:
    assert proc.stdout is not None
    sel = selectors.DefaultSelector()
    try:
        sel.register(proc.stdout, selectors.EVENT_READ)
        ready = sel.select(timeout=timeout)
    finally:
        sel.close()
    assert ready, f"subprocess did not emit readiness signal within {timeout}s (rc={proc.poll()})"
    line = proc.stdout.readline()
    assert line, f"subprocess closed stdout unexpectedly (rc={proc.poll()})"
    return line.strip()


def _run_crash_subprocess_scenario(tmp_path: Path) -> None:
    """Spawn a real receiver subprocess, pause mid-stage, SIGKILL it, inspect disk, restart & verify cleanup."""
    short_ctx = tempfile.TemporaryDirectory(prefix="zcrash-")
    try:
        home = Path(short_ctx.name)
        telemetry_dir = home / "telemetry"
        telemetry_dir.mkdir(mode=0o700)
        os.chmod(telemetry_dir, 0o700)
        owner = _make_owner(home, "session")
        sock_path = telemetry_dir / "capture-v2.sock"

        # Real child process running CaptureServer + Writer; pauses mid-stage after writing ciphertext.
        child_code = f"""
import threading
from pathlib import Path
from queue import Queue
from zeta.telemetry.receiver.store import Writer
from zeta.telemetry.receiver.capture import CaptureServer

home = Path({str(home)!r})
tdir = home / "telemetry"

def hook(cut, info):
    if cut == "pass2_stage_append":
        print("PAUSED", flush=True)
        threading.Event().wait()

writer = Writer(tdir / "telemetry.sqlite3")
writer.start()
server = CaptureServer(tdir, writer, home=home, socket_path=tdir / "capture-v2.sock", fault_hook=hook, force_tx_spill=True)
server.start()
print("READY:" + server.generation, flush=True)
threading.Event().wait()
"""
        proc = subprocess.Popen(
            [sys.executable, "-c", child_code],
            stdout=subprocess.PIPE,
            text=True,
        )
        try:
            ready_line = _read_signal_line(proc, hang_guard(20))
            assert ready_line.startswith("READY:"), ready_line
            first_gen = ready_line.split(":", 1)[1]

            secret = b"CRASH-SECRET-PLAINTEXT-999"
            # >65 KiB payload guarantees at least one canonical encrypted stage frame flushes before pause.
            body = (
                b'{"keep":"safe","big":"'
                + b"A" * 70_000
                + b'","leak":"password='
                + secret
                + b'"}'
            )
            lease = BytesBodyRef(body)
            recorder = SettlingRecorder(ObservationRecorder.capture(home, "session"))
            assert recorder is not None
            handle = recorder.begin_final_body(
                owner, "crash-att-1", lease, _facts(len(body)), socket_path=sock_path,
            )

            paused_line = _read_signal_line(proc, hang_guard(20))
            assert paused_line == "PAUSED", paused_line

            os.kill(proc.pid, signal.SIGKILL)
            proc.wait(timeout=hang_guard(10))
            # The receiver owned the capture and died with it: no terminal exists.
            outcome = handle.handle.wait(timeout=hang_guard(20))
            assert outcome.status == "uploaded"
            assert lease.released

            # Inspect retained files BEFORE restart cleanup: ciphertext exists, ZERO plaintext, ZERO redacted spool!
            retained_spools = [
                p for p in telemetry_dir.iterdir()
                if p.name.startswith("capture-") and p.name != "capture-v2.sock"
            ]
            assert any(p.name.startswith("capture-stage-") for p in retained_spools), retained_spools
            _inspect_no_secret_leak(telemetry_dir, None, (secret,), forbid_redacted_file=True)
            assert _row_counts(home) == (0, 0, 0, 0)

            # Restart fresh receiver: startup cleanup must unlink every leftover spool BEFORE readiness.
            writer2 = store.Writer(telemetry_dir / "telemetry.sqlite3")
            writer2.start()
            server2 = CaptureServer(telemetry_dir, writer2, home=home, socket_path=sock_path)
            try:
                removed = server2.start()
                assert removed >= len(retained_spools)
                # The restarted receiver counts what its predecessor lost (an upper bound).
                assert server2.health_snapshot["receiver_down_unrecorded_attempts"] in (1, 2)
                assert server2.generation != first_gen
                leftovers = [
                    p.name for p in telemetry_dir.iterdir()
                    if p.name.startswith("capture-") and p.name != "capture-v2.sock"
                ]
                assert leftovers == []
                # Subsequent capture works cleanly on restarted receiver.
                lease2 = BytesBodyRef(body)
                out2 = recorder.begin_final_body(
                    owner, "crash-att-2", lease2, _facts(len(body)), socket_path=sock_path,
                ).wait(timeout=hang_guard(20))
                assert out2.status == "available"
                assert reader.observation_content(home, owner, "call-1", "provider_attempt", 0).status == "available"
            finally:
                server2.close()
                writer2.close()
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=hang_guard(10))
    finally:
        short_ctx.cleanup()


def _run_lifecycle_scenario(tmp_path: Path, scenario: str, monkeypatch: pytest.MonkeyPatch) -> None:
    if scenario == "crash-subprocess-and-restart-cleanup":
        _run_crash_subprocess_scenario(tmp_path)
        return

    if scenario == "v1-readable-and-v2-only-writes":
        v1_payload = b'"same redacted bytes"'
        v1_hash = hashlib.sha256(v1_payload).hexdigest()
        v1_compressed = zlib.compress(v1_payload, level=1)

        def seed_v6_db(db_path: Path) -> None:
            # Build a real schema-6 database (pre-slice-2a) containing a v1 blob, then let Writer migrate it to v7.
            conn = sqlite3.connect(db_path)
            try:
                conn.execute("PRAGMA journal_mode = WAL")
                for stmt in store.SCHEMA.split(";"):
                    if stmt.strip():
                        conn.execute(stmt)
                conn.execute("INSERT INTO viewer_meta (singleton, schema_version) VALUES (1, 5)")
                for stmt in store.MIGRATIONS_2:
                    conn.execute(stmt)
                for stmt in _schema.V3_SCHEMA:
                    if stmt.strip():
                        conn.execute(stmt)
                conn.execute("CREATE INDEX IF NOT EXISTS spans_start ON spans(start_ns)")
                for stmt in store._V5_SCHEMA:
                    conn.execute(stmt)
                for stmt in content.SCHEMA:
                    conn.execute(stmt)
                conn.execute("PRAGMA user_version = 6")
                conn.commit()
            finally:
                conn.close()

        with _capture_env(tmp_path, seed_db=seed_v6_db) as env:
            # Insert a pre-existing v1 row (representation_version=1) under the migrated DB.
            with closing(sqlite3.connect(database_path(env.home))) as db:
                assert db.execute("PRAGMA user_version").fetchone()[0] == store.SCHEMA_VERSION
                db.execute(
                    "INSERT INTO content_blobs (hash, codec, uncompressed_bytes, compressed_bytes, content, representation_version) "
                    "VALUES (?, 'zlib', ?, ?, ?, 1)",
                    (v1_hash, len(v1_payload), len(v1_compressed), v1_compressed),
                )
                db.execute(
                    "INSERT INTO content_observations VALUES (?, ?, 'v1-call', 'acp', 0, 1)",
                    (env.owner.source_session_id, env.owner.source_incarnation_id),
                )
                db.execute(
                    "INSERT INTO content_refs VALUES (?, ?, 'v1-call', 'acp', 0, ?, NULL)",
                    (env.owner.source_session_id, env.owner.source_incarnation_id, v1_hash),
                )
                db.commit()
            # v1 blob remains readable through the supported reader!
            v1_read = reader.observation_content(env.home, env.owner, "v1-call", "acp", 0)
            assert v1_read == ("available", "same redacted bytes")
            # A safe scalar has identical canonical bytes in both formats.
            # Its v2 manifest must not refer to the legacy v1 row.
            new_raw = v1_payload
            lease = BytesBodyRef(new_raw)
            out = env.recorder.begin_final_body(
                env.owner, "v2-att", lease, _facts(len(new_raw), group_id="v2-call"), socket_path=env.socket_path,
            ).wait(timeout=hang_guard(20))
            assert out.status == "available" and out.representation_version == 2
            v2_read = reader.observation_content(env.home, env.owner, "v2-call", "provider_attempt", 0)
            assert v2_read == ("available", "same redacted bytes")
            assert out.redacted_hash == v1_hash
            with closing(sqlite3.connect(database_path(env.home))) as db:
                ver = db.execute(
                    "SELECT representation_version FROM content_refs JOIN content_blobs ON blob_hash=hash "
                    "WHERE group_id='v2-call'",
                ).fetchone()[0]
                assert ver == 2
                assert db.execute("SELECT representation_version FROM content_blobs WHERE hash=?", (v1_hash,)).fetchone()[0] == 1
            _assert_zero_spools(env)
        return

    if scenario.startswith("tamper-pass1-metadata-"):
        if scenario.endswith("assignment"):
            secret = b"SECRET-LATE-ASSIGN-999"
            raw = b'{"safe":"ok","s":"' + b"x" * 1024 + b" password=" + secret + b'"}'
        elif scenario.endswith("url"):
            secret = b"SECRET-LATE-URL-999"
            raw = b'{"safe":"ok","u":"https://example.com/' + b"a" * 1024 + b"?token=" + secret + b'"}'
        else:
            secret = b"SECRET-LATE-EMB-999"
            inner = '{"a":"' + "a" * 512 + " password=" + secret.decode() + '"}'
            raw = json.dumps({"safe": "ok", "emb": inner}).encode()

        paused = threading.Event()
        resume = threading.Event()
        inspected: list[bool] = []
        env_box: list[_CaptureEnv] = []

        def hook(cut: str, info: dict[str, object]) -> None:
            if cut == "after_pass1_end":
                _flip_first_scalar_suppress_to_emit(env_box[0].telemetry_dir)
            elif cut == "pass2_scalar_staged" and not paused.is_set():
                # Pause mid-stage AFTER secret bytes entered encrypted staging, BEFORE validation!
                paused.set()
                assert resume.wait(timeout=hang_guard(20))

        with _capture_env(tmp_path, fault_hook=hook, force_tx_spill=True) as env:
            env_box.append(env)
            lease = BytesBodyRef(raw)
            handle = env.recorder.begin_final_body(
                env.owner, "att-tamper-meta", lease, _facts(len(raw)), socket_path=env.socket_path,
            )
            assert paused.wait(timeout=hang_guard(20))
            _inspect_no_secret_leak(env.telemetry_dir, env.server.ledger, (secret,), forbid_redacted_file=True)
            inspected.append(True)
            resume.set()
            outcome = handle.wait(timeout=hang_guard(20))
            assert inspected == [True]
            assert outcome.status == "body_changed"
            assert lease.released
            _assert_zero_spools(env)
            assert _row_counts(env.home) == (0, 0, 0, 0)
        return

    if scenario.startswith("tamper-ciphertext-"):
        # Use >130 KiB payload so canonical staging has >= 3 records (needed for reorder/duplicate).
        raw = (b'{"safe":"' + b"A" * 140_000 + b'"}')
        env_box: list[_CaptureEnv] = []
        mutated = False

        def hook(cut: str, info: dict[str, object]) -> None:
            nonlocal mutated
            if cut == "after_validation_before_finalize" and not mutated:
                mutated = True
                sf = _stage_file_path(env_box[0].telemetry_dir)
                data = bytearray(sf.read_bytes())
                assert len(data) >= 2 * CIPHERTEXT_RECORD_BYTES
                if scenario == "tamper-ciphertext-bitflip":
                    data[100] ^= 0xFF
                elif scenario == "tamper-ciphertext-reorder":
                    r0 = data[:CIPHERTEXT_RECORD_BYTES]
                    r1 = data[CIPHERTEXT_RECORD_BYTES : 2 * CIPHERTEXT_RECORD_BYTES]
                    data[:CIPHERTEXT_RECORD_BYTES] = r1
                    data[CIPHERTEXT_RECORD_BYTES : 2 * CIPHERTEXT_RECORD_BYTES] = r0
                elif scenario == "tamper-ciphertext-duplicate":
                    data[CIPHERTEXT_RECORD_BYTES : 2 * CIPHERTEXT_RECORD_BYTES] = data[:CIPHERTEXT_RECORD_BYTES]
                elif scenario == "tamper-ciphertext-truncate":
                    del data[-10:]
                elif scenario == "tamper-ciphertext-missing-final":
                    del data[-CIPHERTEXT_RECORD_BYTES:]
                elif scenario == "tamper-ciphertext-trailing-bytes":
                    data.extend(data[:CIPHERTEXT_RECORD_BYTES])
                sf.write_bytes(bytes(data))

        with _capture_env(tmp_path, fault_hook=hook) as env:
            env_box.append(env)
            lease = BytesBodyRef(raw)
            outcome = env.recorder.begin_final_body(
                env.owner, "att-ct-tamper", lease, _facts(len(raw)), socket_path=env.socket_path,
            ).wait(timeout=hang_guard(30))
            assert mutated
            assert outcome.status == "transform_integrity_failed"
            assert outcome.redacted_hash is None
            assert lease.released
            _assert_zero_spools(env)
            assert _row_counts(env.home) == (0, 0, 0, 0)
        return

    if scenario in ("tamper-compressed-output", "tamper-manifest-before-commit"):
        raw = b'{"safe":"value","token":"SECRET-COMP"}'

        def hook(cut: str, info: dict[str, object]) -> None:
            if cut == "after_finalize_before_commit":
                cfile = info["compressed_file"]
                assert hasattr(cfile, "fd")
                if scenario == "tamper-compressed-output":
                    os.lseek(cfile.fd, 0, os.SEEK_SET)
                    os.write(cfile.fd, b"\xff\xff\xff\xff")
                else:
                    # Truncate compressed file so manifest canonical_bytes/compressed_bytes mismatch.
                    os.ftruncate(cfile.fd, max(0, cfile.written - 2))

        with _capture_env(tmp_path, fault_hook=hook) as env:
            lease = BytesBodyRef(raw)
            outcome = env.recorder.begin_final_body(
                env.owner, "att-pub-tamper", lease, _facts(len(raw)), socket_path=env.socket_path,
            ).wait(timeout=hang_guard(20))
            assert outcome.status == "transform_integrity_failed"
            assert outcome.redacted_hash is None
            assert lease.released
            _assert_zero_spools(env)
            assert _row_counts(env.home) == (0, 0, 0, 0)
        return

    if scenario.startswith("fault-"):
        target_cut = {
            "fault-after-validation-before-finalize": "after_validation_before_finalize",
            "fault-finalize-frame": "finalize_frame",
            "fault-before-commit-sql": "before_commit_sql",
        }[scenario]
        raw = b'{"safe":"ok","big":"' + b"B" * 70_000 + b'"}'

        def hook(cut: str, info: dict[str, object]) -> None:
            if cut == target_cut:
                if target_cut == "before_commit_sql":
                    raise content.ContentRefused("store_failed")
                raise OSError("injected publish failure")

        with _capture_env(tmp_path, fault_hook=hook) as env:
            lease = BytesBodyRef(raw)
            outcome = env.recorder.begin_final_body(
                env.owner, "att-fault", lease, _facts(len(raw)), socket_path=env.socket_path,
            ).wait(timeout=hang_guard(20))
            assert outcome.status in ("transform_integrity_failed", "store_failed")
            assert outcome.redacted_hash is None
            assert lease.released
            _assert_zero_spools(env)
            assert _row_counts(env.home) == (0, 0, 0, 0)
        return

    if scenario.startswith("cancel-"):
        target_cut = {
            "cancel-after-hello": "after_hello",
            "cancel-pass1-chunk": "pass1_chunk",
            "cancel-before-pass2-begin": "before_pass2_begin",
            "cancel-pass2-scalar-staged": "pass2_scalar_staged",
            "cancel-pass2-stage-append": "pass2_stage_append",
            "cancel-finalize-frame": "finalize_frame",
        }[scenario]
        secret = b"SECRET-CANCEL-999"
        raw = b'{"safe":"ok","big":"' + b"C" * 70_000 + b'","tok":"password=' + secret + b'"}'
        entered = threading.Event()
        release = threading.Event()

        def hook(cut: str, info: dict[str, object]) -> None:
            if cut == target_cut and not entered.is_set():
                entered.set()
                assert release.wait(timeout=hang_guard(20))

        with _capture_env(tmp_path, fault_hook=hook, force_tx_spill=True) as env:
            lease = BytesBodyRef(raw)
            handle = env.recorder.begin_final_body(
                env.owner, "att-cancel", lease, _facts(len(raw)), socket_path=env.socket_path, chunk_size=16_384,
            )
            assert entered.wait(timeout=hang_guard(20))
            if target_cut in ("pass2_scalar_staged", "pass2_stage_append"):
                _inspect_no_secret_leak(env.telemetry_dir, env.server.ledger, (secret,), forbid_redacted_file=True)
            handle.cancel()
            release.set()
            outcome = handle.wait(timeout=hang_guard(20))
            assert lease.released
            if target_cut == "after_hello":
                assert outcome.status in ("cancelled", "connection_lost")
                _assert_zero_spools(env)
                assert _row_counts(env.home) == (0, 0, 0, 0)
            else:
                # The receiver owns an uploaded capture: a client cancel no longer stops it.
                assert outcome.status == "available"
                _assert_zero_spools(env)
                assert _row_counts(env.home) == (1, 1, 1, 1)
        return

    if scenario == "purge-resumes-large-blob":
        raw = random.Random(9).randbytes(256 << 10).hex().encode("ascii")
        with _capture_env(tmp_path) as env:
            lease = BytesBodyRef(raw)
            result = env.recorder.begin_final_body(
                env.owner, "purge-large", lease, _facts(len(raw), media_type="text/plain"),
                socket_path=env.socket_path,
            ).wait(timeout=hang_guard(20))
            assert result.status == "available"
        _delete_owner(env.home, "session", replace=False)
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(content, "PURGE_BYTES_BUDGET", 128 << 10)
            with closing(store._connect(database_path(env.home))) as db:
                size = db.execute("SELECT compressed_bytes FROM content_blobs").fetchone()[0]
                assert size > content.PURGE_BYTES_BUDGET
                sweep = content.Sweep(env.home)
                assert not sweep.step(db)
                assert _row_counts(env.home)[:2] == (0, 0)
                assert not sweep.step(db)
                assert _row_counts(env.home)[2] == 1  # one quantum cannot reclaim the whole blob
                sweep = content.Sweep(env.home)
                for _ in range(10):
                    if sweep.step(db):
                        break
                assert _row_counts(env.home) == (0, 0, 0, 0)
        return

    if scenario.startswith("owner-"):
        cut_map = {
            "owner-deleted-pass1": ("pass1_chunk", False, "source_absent"),
            "owner-replaced-pass2": ("pass2_scalar_staged", True, "source_replaced"),
            "owner-replaced-before-commit": ("before_commit_sql", True, "source_replaced"),
        }
        target_cut, do_replace, expected_err = cut_map[scenario]
        raw = b'{"safe":"ok","big":"' + b"D" * 40_000 + b'"}'
        env_box: list[_CaptureEnv] = []
        done_once = False

        def hook(cut: str, info: dict[str, object]) -> None:
            nonlocal done_once
            if cut == target_cut and not done_once:
                done_once = True
                _delete_owner(env_box[0].home, "session", replace=do_replace)

        with _capture_env(tmp_path, fault_hook=hook, force_tx_spill=True) as env:
            env_box.append(env)
            lease = BytesBodyRef(raw)
            outcome = env.recorder.begin_final_body(
                env.owner, "att-owner-loss", lease, _facts(len(raw)), socket_path=env.socket_path, chunk_size=16_384,
            ).handle.wait(timeout=hang_guard(20))
            assert outcome.status == "uploaded"
            assert lease.released
            # The content leaves with its session: no terminal row, no content, no spool.
            _assert_zero_spools(env)
            assert _row_counts(env.home) == (0, 0, 0, 0)
            with closing(sqlite3.connect(database_path(env.home))) as db:
                assert db.execute("SELECT COUNT(*) FROM capture_terminals").fetchone()[0] == 0, expected_err
        return

    if scenario == "duplicate-before-commit":
        raw = b'{"safe":"dup-before-commit","api_key":"SECRET-DUP1"}'
        entered = threading.Event()
        release = threading.Event()
        coalesced = threading.Event()

        def hook(cut: str, info: dict[str, object]) -> None:
            if cut == "pass1_chunk" and not entered.is_set():
                entered.set()
                assert release.wait(timeout=hang_guard(20))

        with _capture_env(tmp_path, fault_hook=hook) as env:
            # test-contract: seam exact duplicates have no interim protocol reply
            reply_to_duplicate = env.server._reply_to_duplicate

            def observe_duplicate(conn, record, facts_json):
                coalesced.set()
                return reply_to_duplicate(conn, record, facts_json)

            # test-contract: seam observe coalescing before delegating to the real reply
            monkeypatch.setattr(env.server, "_reply_to_duplicate", observe_duplicate)
            lease1 = BytesBodyRef(raw)
            lease2 = BytesBodyRef(raw)
            h1 = env.recorder.begin_final_body(env.owner, "dup-att", lease1, _facts(len(raw)), socket_path=env.socket_path)
            try:
                assert entered.wait(timeout=hang_guard(20))
                h2 = env.recorder.begin_final_body(env.owner, "dup-att", lease2, _facts(len(raw)), socket_path=env.socket_path)
                assert coalesced.wait(timeout=hang_guard(20)), "receiver did not coalesce duplicate HELLO"
            finally:
                release.set()
            o1 = h1.wait(timeout=hang_guard(20))
            o2 = h2.wait(timeout=hang_guard(20))
            assert o1.status == "available" and o2.status == "available"
            assert o1.redacted_hash == o2.redacted_hash
            assert lease1.read_passes == 1
            assert lease2.read_passes == 0, "coalesced duplicate must not re-read raw body"
            assert lease1.released and lease2.released
            assert _row_counts(env.home) == (1, 1, 1, 1)
            _assert_zero_spools(env)
        return

    if scenario == "duplicate-after-commit-before-ack":
        raw = b'{"safe":"dup-after-commit","api_key":"SECRET-DUP2"}'
        entered = threading.Event()
        release = threading.Event()

        def hook(cut: str, info: dict[str, object]) -> None:
            if cut == "after_commit_before_ack" and not entered.is_set():
                entered.set()
                assert release.wait(timeout=hang_guard(20))

        with _capture_env(tmp_path, fault_hook=hook) as env:
            lease1 = BytesBodyRef(raw)
            h1 = env.recorder.begin_final_body(env.owner, "dup-ack-att", lease1, _facts(len(raw)), socket_path=env.socket_path)
            assert entered.wait(timeout=hang_guard(20))
            # Already committed in SQLite, before h1 received its COMPLETE ack!
            lease2 = BytesBodyRef(raw)
            o2 = env.recorder.begin_final_body(env.owner, "dup-ack-att", lease2, _facts(len(raw)), socket_path=env.socket_path).wait(timeout=hang_guard(20))
            release.set()
            o1 = h1.wait(timeout=hang_guard(20))
            assert o1.status == "available" and o2.status == "available"
            assert o1.redacted_hash == o2.redacted_hash
            assert lease2.read_passes == 0
            assert _row_counts(env.home) == (1, 1, 1, 1)
            _assert_zero_spools(env)
        return

    if scenario == "duplicate-after-restart-and-conflict":
        raw = b'{"safe":"dup-restart","api_key":"SECRET-DUP3"}'
        other = b'{"safe":"different-body","api_key":"SECRET-DUP3"}'
        home = tmp_path / "home"
        home.mkdir(mode=0o700)
        telemetry_dir = home / "telemetry"
        telemetry_dir.mkdir(mode=0o700)
        os.chmod(telemetry_dir, 0o700)
        owner = _make_owner(home, "session")
        recorder = SettlingRecorder(ObservationRecorder.capture(home, "session"))
        assert recorder is not None
        sock_path = short_socket_path(home, "dup-restart")

        # Receiver run 1
        w1 = store.Writer(database_path(home))
        w1.start()
        s1 = CaptureServer(telemetry_dir, w1, home=home, socket_path=sock_path)
        s1.start()
        gen1 = s1.generation
        try:
            o1 = recorder.begin_final_body(owner, "dup-restart-att", BytesBodyRef(raw), _facts(len(raw)), socket_path=sock_path).wait(timeout=hang_guard(20))
            assert o1.status == "available"
            assert s1.wait_idle(timeout=hang_guard(10))
            # One attempt has one outcome: the same facts replay the committed
            # content, and a changed body is never read or stored.
            changed = raw.replace(b"dup-restart", b"new-content")
            changed_lease = BytesBodyRef(changed)
            replayed = recorder.begin_final_body(
                owner, "dup-restart-att", changed_lease, _facts(len(raw)), socket_path=sock_path,
            ).wait(timeout=hang_guard(20))
            assert replayed.status == "available" and replayed.redacted_hash == o1.redacted_hash
            assert changed_lease.read_passes == 0
        finally:
            s1.close()
            w1.close()

        # Receiver run 2 (new receiver_generation)
        w2 = store.Writer(database_path(home))
        w2.start()
        s2 = CaptureServer(telemetry_dir, w2, home=home, socket_path=sock_path)
        s2.start()
        assert s2.generation != gen1
        try:
            # Identical redacted content + facts -> idempotent available, still 1 row!
            lease2 = BytesBodyRef(raw)
            o2 = recorder.begin_final_body(owner, "dup-restart-att", lease2, _facts(len(raw)), socket_path=sock_path).wait(timeout=hang_guard(20))
            assert o2.status == "available"
            assert o2.redacted_hash == o1.redacted_hash
            assert lease2.read_passes == 0, "a committed attempt replays without an upload"
            assert _row_counts(home) == (1, 1, 1, 1)

            # Different content for same attempt_id -> redacted_conflict, original preserved!
            o3 = recorder.begin_final_body(owner, "dup-restart-att", BytesBodyRef(other), _facts(len(other)), socket_path=sock_path).wait(timeout=hang_guard(20))
            assert o3.status == "redacted_conflict"
            assert _row_counts(home) == (1, 1, 1, 1)
            assert reader.observation_content(home, owner, "call-1", "provider_attempt", 0) == (
                "available",
                ["o", [[0, "safe", "dup-restart"], [1, REDACTED_SECRET, REDACTED_SECRET]]],
            )
        finally:
            s2.close()
            w2.close()
        return

    if scenario in ("capacity-refused-over-cap-hello", "capacity-latched-during-transform"):
        raw = b'{"safe":"' + b"E" * 70_000 + b'"}'
        probe_home = tmp_path / "probe"
        probe_home.mkdir()
        probe_tdir = probe_home / "telemetry"
        probe_tdir.mkdir(mode=0o700)
        store.open_database(database_path(probe_home))
        from zeta.telemetry.receiver.capacity import measure_retained_files
        base_db = measure_retained_files(database_path(probe_home)).used_bytes
        shutil.rmtree(probe_home)
        if scenario == "capacity-refused-over-cap-hello":
            # Start over cap so startup latches refusing before capture readiness.
            with _capture_env(tmp_path, max_bytes=max(1, base_db - 1)) as env:
                assert not env.writer.capacity.admits_raw()
                lease = BytesBodyRef(raw)
                outcome = env.recorder.begin_final_body(
                    env.owner, "att-cap-hello", lease, _facts(len(raw)), socket_path=env.socket_path,
                ).wait(timeout=hang_guard(20))
                assert outcome.status == "capacity_refused"
                assert outcome.redacted_hash is None
                assert lease.released
                _assert_zero_spools(env)
                assert _row_counts(env.home) == (0, 0, 0, 0)
        else:
            # The reserved body fits before admission, then staging crosses the cap.
            raw = b'{"safe":"' + b"E" * 140_000 + b'"}'
            cap = 2 << 20
            env_box: list[_CaptureEnv] = []
            sampled = False

            def hook(cut: str, info: dict[str, object]) -> None:
                nonlocal sampled
                if cut == "pass2_stage_append" and info.get("frame_index") == 1 and not sampled:
                    env = env_box[0]
                    padding = env.telemetry_dir / "capture-stage-latched1.enc"
                    with padding.open("wb") as file:
                        padding.chmod(0o600)
                        file.truncate(cap + 1)
                    try:
                        env.writer.capacity.sample("timer")
                        sampled = not env.writer.capacity.admits_raw()
                    finally:
                        padding.unlink()

            with _capture_env(tmp_path, max_bytes=cap, fault_hook=hook) as env:
                env_box.append(env)
                lease = BytesBodyRef(raw)
                outcome = env.recorder.begin_final_body(
                    env.owner, "att-cap-mid", lease, _facts(len(raw)), socket_path=env.socket_path,
                ).wait(timeout=hang_guard(20))
                assert sampled
                assert outcome.status == "available"
                assert outcome.redacted_hash is not None
                assert lease.released
                _assert_zero_spools(env)
        return

    if scenario in ("bounded-compressed-publication", "bounded-incompressible-publication"):
        raw = (b"q" * (2 << 20) if scenario == "bounded-compressed-publication"
               else random.Random(5).randbytes(2 << 20).hex().encode("ascii"))
        commit_peak: list[int] = []

        def hook(cut: str, _info: dict[str, object]) -> None:
            if cut == "after_finalize_before_commit":
                tracemalloc.start()
            elif cut == "before_commit_sql":
                commit_peak.append(tracemalloc.get_traced_memory()[1])
                tracemalloc.stop()

        try:
            with _capture_env(tmp_path, fault_hook=hook) as env:
                facts = _facts(len(raw), media_type="text/plain")
                lease = BytesBodyRef(raw)
                result = env.recorder.begin_final_body(
                    env.owner, "large-publish", lease, facts, socket_path=env.socket_path,
                ).wait(timeout=hang_guard(30))
                assert result.status == "available"
                assert commit_peak and commit_peak[0] < 1 << 20, commit_peak
                assert reader.observation_content(env.home, env.owner, facts.group_id, facts.kind, 0) == (
                    "available", raw.decode(),
                )
                _assert_zero_spools(env)
        finally:
            if tracemalloc.is_tracing():
                tracemalloc.stop()
        return

    raise AssertionError(f"unhandled scenario {scenario}")


@pytest.mark.parametrize(("case_id", "payload"), _PUBLIC_TABLE, ids=[row[0] for row in _PUBLIC_TABLE])
def test_public_capture_v2_matrix(
    tmp_path: Path, case_id: str, payload: object, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One public table-driven test across ObservationRecorder.begin_final_body, real socket, sole writer, and reader."""
    if isinstance(payload, _BodyCase):
        _run_body_case(tmp_path, payload)
    else:
        assert isinstance(payload, str)
        _run_lifecycle_scenario(tmp_path, payload, monkeypatch)


# -- Focused crypto, filesystem, RSS, and architecture gates ---------------------------


def test_aead_roundtrip_distinct_ciphertext_and_counter_exhaustion(tmp_path: Path) -> None:
    """Verify AES-256-GCM 65,541->65,557 record size, distinct ciphertexts, and counter-wrap refusal."""
    key = AESGCM.generate_key(bit_length=256)
    ct = AESGCM(key).encrypt(b"\x01\x02\x03\x04" + b"\x00" * 8, b"\x00" * PLAINTEXT_RECORD_BYTES, b"aad")
    assert len(ct) == CIPHERTEXT_RECORD_BYTES

    tdir = tmp_path / "telemetry"
    tdir.mkdir(mode=0o700)
    os.chmod(tdir, 0o700)
    ledger = SpoolLedger(tdir)
    ledger.open_and_cleanup()
    try:
        gen = b"\xaa" * 16
        cts: list[bytes] = []
        for idx in range(2):
            stage = EncryptedCanonicalStage(ledger, ("s", "i"), f"same-{idx}", gen)
            stage.append(b'"identical-canonical-plaintext"')
            stage.seal_validated()
            sf = _stage_file_path(tdir)
            cts.append(sf.read_bytes())
            stage.abort()
        assert len(cts[0]) == CIPHERTEXT_RECORD_BYTES
        assert cts[0] != cts[1], "identical attempts must produce unrelated ciphertext"
        assert b"identical-canonical-plaintext" not in cts[0]

        # Counter exhaustion must refuse before wrap with generic transform_integrity_failed.
        stage_wrap = EncryptedCanonicalStage(ledger, ("s", "i"), "wrap", gen)
        # test-contract: seam exercise counter exhaustion boundary without writing 2^62 records
        stage_wrap._canon_counter = MAX_CANONICAL_COUNTER
        with pytest.raises(TransformIntegrityError, match="^transform_integrity_failed$"):
            stage_wrap.seal_validated()
        stage_wrap.abort()
    finally:
        ledger.close()


def test_secure_0600_unsafe_entries_and_core_dump_disable(tmp_path: Path) -> None:
    """Verify RLIMIT_CORE==0, 0600 spool creation, and refusal of symlink/hardlink/bad-mode/FIFO/bad-dir."""
    disable_core_dumps()
    soft, _ = resource.getrlimit(resource.RLIMIT_CORE)
    assert soft == 0

    # Bad directory mode (0o755) must be refused.
    bad_dir = tmp_path / "bad_dir"
    bad_dir.mkdir(mode=0o755)
    os.chmod(bad_dir, 0o755)
    with pytest.raises(UnsafeSpoolError):
        SpoolLedger(bad_dir).open_and_cleanup()

    # Symlink telemetry directory must be refused.
    real_dir = tmp_path / "real_dir"
    real_dir.mkdir(mode=0o700)
    os.chmod(real_dir, 0o700)
    link_dir = tmp_path / "link_dir"
    link_dir.symlink_to(real_dir)
    with pytest.raises(UnsafeSpoolError):
        SpoolLedger(link_dir).open_and_cleanup()

    # Unsafe existing spool entries: symlink, hardlink, bad mode 0o644, FIFO.
    for kind in ("symlink", "hardlink", "mode644", "fifo"):
        tdir = tmp_path / f"unsafe-{kind}"
        tdir.mkdir(mode=0o700)
        os.chmod(tdir, 0o700)
        target = tdir / "capture-stage-evil.enc"
        if kind == "symlink":
            outside = tmp_path / "outside.txt"
            outside.write_text("x")
            target.symlink_to(outside)
        elif kind == "hardlink":
            other = tdir / "other.txt"
            other.write_bytes(b"x")
            os.link(other, target)
        elif kind == "mode644":
            target.write_bytes(b"x")
            os.chmod(target, 0o644)
        elif kind == "fifo":
            os.mkfifo(target, 0o600)
        with pytest.raises(UnsafeSpoolError):
            SpoolLedger(tdir).open_and_cleanup()


def test_giant_scalar_and_deep_nesting_fixed_rss_and_two_reads(tmp_path: Path) -> None:
    """Verify >1 MiB giant scalars and 1,500-deep nesting stay bounded in memory with exactly 2 body reads."""
    with _capture_env(tmp_path) as env:
        # 1. Giant 1.5 MiB assignment/URL/embedded-JSON scalars
        giant_safe = "S" * (700 * 1024)
        giant_secret = "A" * (700 * 1024) + " password=GIANT-SECRET-TAIL"
        raw_giant = json.dumps({"safe": giant_safe, "payload": giant_secret}).encode()
        lease = BytesBodyRef(raw_giant)

        tracemalloc.start()
        try:
            _, peak_before = tracemalloc.get_traced_memory()
            outcome = env.recorder.begin_final_body(
                env.owner, "giant-att", lease, _facts(len(raw_giant), group_id="giant"), socket_path=env.socket_path,
            ).wait(timeout=hang_guard(60))
            _, peak_after = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()

        assert outcome.status == "available"
        assert lease.read_passes == 1
        assert lease.released
        # Incremental traced Python heap stays well below the 16 MiB worker + 8 MiB client cap.
        assert (peak_after - peak_before) < 16 * 1024 * 1024
        res = reader.observation_content(env.home, env.owner, "giant", "provider_attempt", 0)
        assert res.status == "available"
        members = _v2_obj_map(res.content)
        assert members == [(0, "safe", giant_safe), (1, "payload", REDACTED_SECRET)]
        _inspect_no_secret_leak(env.telemetry_dir, env.server.ledger, (b"GIANT-SECRET-TAIL",))
        _assert_zero_spools(env)

        # 2. Deep nesting (depth 1,500 > Python default recursion limit 1000 & > 64-frame in-memory stack!)
        depth = 1500
        raw_deep = (b"[" * depth) + b'"password=DEEP-SECRET"' + (b"]" * depth)
        lease_deep = BytesBodyRef(raw_deep)
        out_deep = env.recorder.begin_final_body(
            env.owner, "deep-att", lease_deep, _facts(len(raw_deep), group_id="deep", attempt_ordinal=1),
            socket_path=env.socket_path,
        ).wait(timeout=hang_guard(60))
        assert out_deep.status == "available"
        assert lease_deep.read_passes == 1
        assert lease_deep.released
        res_deep = reader.observation_content(env.home, env.owner, "deep", "provider_attempt", 1)
        assert res_deep.status == "available"
        # Unwrap 1,500 tagged arrays iteratively to confirm leaf was suppressed.
        cur = res_deep.content
        for _ in range(depth):
            assert isinstance(cur, list) and len(cur) == 2 and cur[0] == "a"
            cur = cur[1][0]
        assert cur == REDACTED_SECRET
        _inspect_no_secret_leak(env.telemetry_dir, env.server.ledger, (b"DEEP-SECRET",))
        _assert_zero_spools(env)



def _scratch_files(directory: Path) -> list[Path]:
    return list(directory.glob("capture-parser-*.enc"))


@pytest.mark.parametrize("tamper_pass", [0, 1, 2])
def test_parser_scratch_pass_boundaries(
    tmp_path: Path, tamper_pass: int,
) -> None:
    key = b"private-parser-key-witness"
    width = 513
    depth = 192
    obj = b"{" + b",".join(b'"' + key + str(i).encode() + b'":0' for i in range(width)) + b"}"
    body = b'{"child":' * depth + obj + b"}" * depth
    snapshots: list[tuple[int, str, bytes]] = []
    boundaries: list[tuple[str, bool]] = []
    context: dict[str, object] = {}
    def hook(point: str, data: dict[str, object]) -> None:
        directory = tmp_path / "home" / "telemetry"
        if point == "parser_scratch_sorted":
            pass_no = int(str(data["pass"]))
            paths = _scratch_files(directory)
            if len(paths) != 1:
                return
            path = paths[0]
            raw = path.read_bytes()
            snapshots.append((pass_no, path.name, raw))
            context["safe_hook_fields"] = set(data) == {"pass", "merged"}
            context["merge_seen"] = data["merged"]
            context["mode"] = stat.S_IMODE(path.stat().st_mode)
            if pass_no == tamper_pass:
                with path.open("r+b") as f:
                    f.write(bytes([raw[0] ^ 1]))
        elif point in ("after_pass1_end", "after_pass2_end", "after_finalize_before_commit"):
            boundaries.append((point, not _scratch_files(directory)))

    with _capture_env(tmp_path, fault_hook=hook) as env:
        for attempt in range(2 if not tamper_pass else 1):
            lease = BytesBodyRef(body)
            outcome = env.recorder.begin_final_body(
                env.owner, f"parser-{attempt}", lease,
                _facts(len(body), group_id=f"parser-{attempt}"), socket_path=env.socket_path,
            ).wait(timeout=hang_guard(30))
            assert outcome.status == ("transform_integrity_failed" if tamper_pass else "available"), (
                f"pass {tamper_pass} parser scratch tamper must refuse publication"
            )
            _assert_zero_spools(env)
        assert snapshots, "both passes must sort encrypted parser scratch, not retain live object key maps"
        assert [p for p, _, _ in snapshots] == ([1, 2, 1, 2] if not tamper_pass else list(range(1, tamper_pass + 1)))
        assert context == {"safe_hook_fields": True, "merge_seen": True, "mode": 0o600}
        assert all(clean for _, clean in boundaries), "scratch must be removed before READY or finalize"
        assert len({name for _, name, _ in snapshots}) == len(snapshots)
        assert len({raw for _, _, raw in snapshots}) == len(snapshots), "no cross-pass or cross-attempt scratch token"
        assert all(key not in raw for _, _, raw in snapshots), "source keys must not be persisted as plaintext"


def test_parser_scratch_bounds_live_object_state(tmp_path: Path) -> None:
    from zeta.telemetry.transform import TwoPassTransformSession

    directory = tmp_path / "telemetry"
    directory.mkdir(mode=0o700)
    ledger = SpoolLedger(directory)
    ledger.open_and_cleanup()
    try:
        session = TwoPassTransformSession(ledger, ("s", "i"), "ram", "application/json", b"a" * 16)
        def chunks():
            # Leave thousands of live ancestors, each with its own already-seen key.
            for _ in range(8192):
                yield b'{"child":'
            yield b'{"k0":0'
            # Keep the innermost object open while growing its width.
            for i in range(1, 8192):
                yield f',"k{i}":0'.encode()
            yield b"}" * 8193

        def feed_bounded(feed):
            scale = 1 if sys.platform == "darwin" else 1024
            rss_before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            tracemalloc.start()
            try:
                count = 0
                for chunk in chunks():
                    feed(chunk)
                    count += len(chunk)
                _, peak = tracemalloc.get_traced_memory()
            finally:
                tracemalloc.stop()
            rss_growth = (resource.getrusage(resource.RUSAGE_SELF).ru_maxrss - rss_before) * scale
            assert peak < 1024 * 1024, f"live parser heap grows with input depth/width: {peak} bytes"
            assert rss_growth < 16 * 1024 * 1024, f"incremental worker RSS: {rss_growth} bytes"
            return count

        try:
            session.begin_pass1()
            count = feed_bounded(session.feed_pass1)
            session.end_pass1(count)
            session.begin_pass2()
            assert feed_bounded(session.feed_pass2) == count
            finalized = session.end_pass2(count)
            ledger.purge_file(finalized.compressed_file)
            ledger.purge_file(finalized.redacted_file)
        finally:
            session.abort()
        assert not _scratch_files(directory)
    finally:
        ledger.close()


def test_parser_scratch_compares_exact_keys_on_tag_collision(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    blake2b = hashlib.blake2b

    class ConstantTag:
        def update(self, _data: bytes) -> None:
            pass

        def digest(self) -> bytes:
            return b"\0" * 16

    def collide(*args, **kwargs):
        if kwargs.get("digest_size") == 16 and kwargs.get("key"):
            return ConstantTag()
        return blake2b(*args, **kwargs)

    monkeypatch.setattr(hashlib, "blake2b", collide)
    # Differ only in the first byte, behind identical encrypted key fragments.
    tail = b"q" * 500
    first = b'"a' + tail + b'":0'
    others = b",".join(b'"' + str(i).encode() + b'":0' for i in range(130))
    prefix = b"{" + first + b"," + others + b',"'
    with _capture_env(tmp_path) as env:
        for label, initial, expected in (
            ("distinct", b"b", "available"),
            ("duplicate", b"\\u0061", "content_invalid"),
        ):
            body = prefix + initial + tail + b'":0}'
            lease = BytesBodyRef(body)
            outcome = env.recorder.begin_final_body(
                env.owner, label, lease, _facts(len(body), group_id=label), socket_path=env.socket_path,
            ).wait(timeout=hang_guard(30))
            assert outcome.status == expected, "comparison tags are not decoded-key equality"
            assert lease.read_passes == 1
            _assert_zero_spools(env)


def test_parser_scratch_spools_tracked_and_purged(tmp_path: Path) -> None:
    from zeta.telemetry.transform import TwoPassTransformSession

    directory = tmp_path / "telemetry"
    directory.mkdir(mode=0o700)
    ledger = SpoolLedger(directory)
    ledger.open_and_cleanup()
    try:
        session = TwoPassTransformSession(ledger, ("s", "i"), "cap", "application/json", b"a" * 16)
        session.begin_pass1()
        try:
            session.feed_pass1(b'{"' + b"a" * 8192)
            (path,) = _scratch_files(directory)
            assert path.stat().st_size > 0
            assert ledger.snapshot()["spool_bytes"] >= path.stat().st_size
        finally:
            session.abort()
        assert not _scratch_files(directory)
        assert ledger.snapshot()["spool_bytes"] == 0
    finally:
        ledger.close()


def test_capture_admits_into_fifo_while_child_is_busy(tmp_path: Path, monkeypatch) -> None:
    from zeta.telemetry import capture_client

    first_hello = threading.Event()
    first_chunk = threading.Event()
    release = threading.Event()
    barrier = threading.Barrier(2)
    replies = {name: threading.Event() for name in ("first", "second", "blocker", "cancel-queued")}
    reply_kind = {}
    child_pids = []
    finalized = []
    committed = []
    # The ``available`` terminal is durable before the post-commit hook runs: wait for the hook itself.
    committed_seen = {name: threading.Event() for name in replies}
    writer_effects = []
    recv_frame = capture_client._CancellableStream.recv_frame
    connect = sqlite3.connect

    def observe_reply(stream, **kwargs):
        kind, data = recv_frame(stream, **kwargs)
        name = threading.current_thread().name.removeprefix("zeta-capture-")
        if name in replies and kind in (capture_client.FrameType.ADMIT, capture_client.FrameType.REFUSE):
            reply_kind[name] = (kind, capture_client.decode_json_payload(data))
            replies[name].set()
        return kind, data

    def observe_writer(*args, **kwargs):
        conn = connect(*args, **kwargs)

        def trace(sql):
            if sql.startswith(("INSERT INTO capture_incarnations", "INSERT INTO content_attempts")):
                writer_effects.append((threading.get_ident(), id(conn)))

        conn.set_trace_callback(trace)
        return conn

    def hook(point: str, data: dict[str, object]) -> None:
        if point == "after_hello" and data["attempt_id"] in ("first", "second"):
            if data["attempt_id"] == "first":
                first_hello.set()
            barrier.wait(timeout=hang_guard())
            if data["attempt_id"] == "second" and not first_chunk.wait(timeout=hang_guard()):
                raise OSError("first capture did not reach the child")
        elif point == "pass1_chunk":
            child_pids.append(data["worker_pid"])
            first_chunk.set()
            if not release.wait(timeout=hang_guard(15)):
                raise OSError("test did not release the transform")
        elif point == "after_finalize_before_commit":
            finalized.append(data["attempt_id"])
        elif point == "after_commit_before_ack":
            committed.append(data["attempt_id"])
            committed_seen[data["attempt_id"]].set()

    monkeypatch.setattr(capture_client._CancellableStream, "recv_frame", observe_reply)
    monkeypatch.setattr(sqlite3, "connect", observe_writer)
    with _capture_env(tmp_path, fault_hook=hook) as env:
        def start(label):
            body = json.dumps({"safe": label}).encode()
            lease = BytesBodyRef(body)
            handle = env.recorder.begin_final_body(
                env.owner, label, lease, _facts(len(body), group_id=label), socket_path=env.socket_path,
            )
            return handle, lease

        def assert_admitted(label):
            assert replies[label].wait(timeout=hang_guard()), f"no admission reply for {label}"
            assert reply_kind[label][0] is capture_client.FrameType.ADMIT, (
                f"{label} must be admitted while the first transform is held; got {reply_kind[label]}"
            )

        first, first_lease = start("first")
        try:
            assert first_hello.wait(timeout=hang_guard())
            second, second_lease = start("second")
            assert first_chunk.wait(timeout=hang_guard())
            assert_admitted("first")
            assert_admitted("second")
            # Admission is acceptance into the spool: both uploads finish while the child is held.
            assert second.handle.wait(hang_guard()).status == "uploaded"
            assert first.handle.wait(hang_guard()).status == "uploaded"
            assert finalized == committed == []
        finally:
            release.set()
        assert first.wait(timeout=hang_guard()).status == "available"
        assert second.wait(timeout=hang_guard()).status == "available"
        assert first_lease.released and second_lease.released
        assert committed_seen["second"].wait(timeout=hang_guard())
        assert finalized == committed == ["first", "second"]

        release.clear()
        first_chunk.clear()
        blocker, _ = start("blocker")
        try:
            assert first_chunk.wait(timeout=hang_guard())
            queued, queued_lease = start("cancel-queued")
            assert_admitted("cancel-queued")
            assert queued.handle.wait(hang_guard()).status == "uploaded"
            # The receiver owns a queued capture: a client cancel after the upload changes nothing.
            queued.cancel()
            assert queued_lease.released
        finally:
            release.set()
        assert blocker.wait(timeout=hang_guard()).status == "available"
        assert queued.wait(timeout=hang_guard()).status == "available"
        assert committed_seen["cancel-queued"].wait(timeout=hang_guard())
        assert finalized == committed == ["first", "second", "blocker", "cancel-queued"]
        assert _row_counts(env.home) == (4, 4, 4, 4)
        assert len(writer_effects) == 5 and len(set(writer_effects)) == 1
        (child_pid,) = set(child_pids)
        assert child_pid != os.getpid()
        os.kill(child_pid, 0)
        _assert_zero_spools(env)
    assert not env.socket_path.exists()
    with pytest.raises(ProcessLookupError):
        os.kill(child_pid, 0)


@pytest.mark.platform
def test_cancelled_stopped_transform_is_reaped_and_generation_is_replaced(tmp_path: Path) -> None:
    import shutil
    import signal

    stopped, replaced = threading.Event(), threading.Event()
    pids: list[int] = []

    def hook(point: str, info: dict[str, object]) -> None:
        if point == 'pass1_chunk' and not pids:
            pid = info['worker_pid']
            assert isinstance(pid, int) and pid != os.getpid()
            os.kill(pid, signal.SIGSTOP)
            pids.append(pid)
            stopped.set()
        elif point == 'worker_replaced':
            replaced.set()

    with _capture_env(tmp_path, fault_hook=hook) as env:
        raw = b'{"safe":"replacement proof"}'
        old_generation = env.server.generation
        lease = BytesBodyRef(raw)
        handle = env.recorder.begin_final_body(
            env.owner, 'old-worker', lease, _facts(len(raw)), socket_path=env.socket_path,
        )
        assert stopped.wait(timeout=hang_guard(10))
        shutil.rmtree(env.home / 'sessions' / env.owner.source_session_id)
        assert replaced.wait(timeout=hang_guard(10))
        # The owner is gone, so its capture ends with no content and no terminal row.
        assert handle.handle.wait(timeout=hang_guard(10)).status == 'uploaded'
        assert lease.released
        with pytest.raises(ProcessLookupError):
            os.kill(pids[0], 0)
        assert _row_counts(env.home) == (0, 0, 0, 0)
        _assert_zero_spools(env)
        owner = _make_owner(env.home, 'session')
        recorder = SettlingRecorder(ObservationRecorder.capture(env.home, owner.source_session_id))
        assert recorder is not None
        result = recorder.begin_final_body(
            owner, 'new-worker', BytesBodyRef(raw), _facts(len(raw)), socket_path=env.socket_path,
        ).wait(timeout=hang_guard(10))
        assert result.status == 'available'
        assert env.server.generation != old_generation


def test_failure_after_commit_does_not_store_a_failed_terminal(tmp_path: Path) -> None:
    def hook(cut: str, info: dict[str, object]) -> None:
        if cut == "after_commit_before_ack" and info.get("attempt_id") == "after-commit":
            raise OSError("fault after commit")

    with _capture_env(tmp_path, fault_hook=hook) as env:
        body = b'{"safe":true}'
        outcome = env.recorder.begin_final_body(
            env.owner, "after-commit", BytesBodyRef(body), _facts(len(body)), socket_path=env.socket_path,
        ).wait(timeout=hang_guard(10))
        assert outcome.status == "available"
        assert env.server.wait_idle(timeout=hang_guard())
        with closing(sqlite3.connect(database_path(env.home))) as db:
            # The content transaction wrote ``available``; the later failure cannot replace it.
            assert db.execute("SELECT attempt, status FROM capture_terminals").fetchall() == [("after-commit", "available")]


def test_final_body_uses_one_child_for_overlapping_attempts(tmp_path, monkeypatch):
    first_chunk, second_hello, release = (threading.Event() for _ in range(3))
    pids = []

    def no_local_transform(*args, **kwargs):
        pytest.fail("final-body capture entered the receiver's local transform")

    # This class remains usable by transcript canonicalization outside this test.
    from zeta.telemetry.transform import TwoPassTransformSession

    # test-contract: seam fail if the receiver enters a local transform instead of execing the child
    monkeypatch.setattr(TwoPassTransformSession, "__init__", no_local_transform)

    def fault(point, info):
        if point == "after_hello" and info["attempt_id"] == "second":
            second_hello.set()
        if point == "pass1_chunk":
            pids.append(info["worker_pid"])
            if not first_chunk.is_set():
                first_chunk.set()
                assert release.wait(hang_guard())
            else:
                raise OSError("abort the second transform")

    with _capture_env(tmp_path, fault_hook=fault) as env:
        first, second = BytesBodyRef(b"{}"), BytesBodyRef(b"{}")
        try:
            a = env.recorder.begin_final_body(env.owner, "first", first, _facts(2), socket_path=env.socket_path)
            assert first_chunk.wait(hang_guard())
            b = env.recorder.begin_final_body(env.owner, "second", second, _facts(2), socket_path=env.socket_path)
            assert second_hello.wait(hang_guard())
            release.set()
            assert a.wait(hang_guard()).status == "available"
            assert b.wait(hang_guard()).status == "transform_integrity_failed"
            assert len(pids) == 2 and pids[0] == pids[1] != os.getpid()
            assert first.released and second.released
            assert env.server.wait_idle(timeout=hang_guard())
            ledger = env.server.ledger.snapshot()
            assert (ledger["file_count"], ledger["tracked_fd_count"], ledger["spool_bytes"]) == (0, 0, 0)
            assert _row_counts(env.home)[:3] == (1, 1, 1)
        finally:
            release.set()


@pytest.mark.platform
@pytest.mark.parametrize("end", ["cancel", "owner_loss", "shutdown", "timer"])
def test_ingress_reservations(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, end: str) -> None:
    """The ``2 * wire_bytes`` reservation is held from ADMIT to the job's terminal state."""
    from zeta.telemetry import capture_client

    cap = 16 << 20
    hold = threading.Event()
    held = threading.Event()
    release = threading.Event()
    admission_frames = {}
    recv_frame = capture_client._CancellableStream.recv_frame

    def observe(stream, **kwargs):
        kind, payload = recv_frame(stream, **kwargs)
        if kind in (capture_client.FrameType.ADMIT, capture_client.FrameType.REFUSE):
            admission_frames[threading.current_thread().name.removeprefix("zeta-capture-")] = kind
        return kind, payload

    def hook(point, _info):
        if point == "pass1_chunk" and hold.is_set() and not held.is_set():
            held.set()
            if not release.wait(timeout=hang_guard(15)):
                raise OSError("test did not release capture")

    def reserved() -> int:
        # test-contract: seam the admission owner's reservation total has no health field.
        return env.server._admission.reserved

    monkeypatch.setattr(capture_client._CancellableStream, "recv_frame", observe)
    with _capture_env(tmp_path, max_bytes=cap, fault_hook=hook, owner_sweep_interval=0.02) as env:
        padding = env.telemetry_dir / "capture-stage-budget01.enc"
        used = env.writer.capacity.snapshot().used_bytes
        assert used is not None
        with padding.open("wb") as file:
            padding.chmod(0o600)
            file.truncate(cap - used - (1 << 20))
        env.writer.capacity.sample("timer")

        def start(label, body=b'{"safe":true}', *, owner=env.owner, recorder=env.recorder):
            lease = BytesBodyRef(body)
            handle = recorder.begin_final_body(
                owner, label, lease, _facts(len(body), group_id=label), socket_path=env.socket_path,
            )
            return handle, lease

        if end == "cancel":
            # The wire body fits in remaining space, but its doubled charge does not.
            large, large_lease = start("large", b'"' + b'x' * (768 << 10) + b'"')
            assert large.wait(timeout=hang_guard()).status == "capacity_refused", "2x charge must be refused before ADMIT"
            assert admission_frames["large"] is capture_client.FrameType.REFUSE
            assert large_lease.released and large_lease.read_calls == 0

        other_owner = _make_owner(env.home, "other")
        other = SettlingRecorder(ObservationRecorder.capture(env.home, "other"))
        assert other is not None
        hold.set()
        first_body = b'"' + b'f' * (192 << 10) + b'"' if end == "cancel" else b'{"safe":true}'
        first, _ = start("first", first_body)
        closer = None
        try:
            assert held.wait(timeout=hang_guard())
            if end == "cancel":
                # Each charge fits alone, but the sum with the held reservation exceeds headroom.
                conflict, conflict_lease = start("byte-full", b'"' + b'b' * (192 << 10) + b'"')
                assert conflict.wait(timeout=hang_guard()).status == "capacity_refused"
                assert admission_frames["byte-full"] is capture_client.FrameType.REFUSE
                assert conflict_lease.released and conflict_lease.read_calls == 0
            queued, lease = start("queued", owner=other_owner, recorder=other)
            assert queued.handle.wait(hang_guard()).status == "uploaded", "a small body fits while the child is held"
            assert lease.released and env.server.health_snapshot["raw_credits"] == 0
            charged = reserved()
            assert charged > 0
            if end == "cancel":
                # The receiver owns the queued capture: a client cancel after the upload changes nothing.
                queued.cancel()
                assert reserved() == charged
            elif end == "owner_loss":
                shutil.rmtree(env.home / "sessions" / "other")
                replacement, _ = start("replacement")
                assert replacement.handle.wait(hang_guard()).status == "uploaded"
            elif end == "shutdown":
                closer = threading.Thread(target=env.server.close, daemon=True)
                closer.start()
                assert queued.wait(timeout=hang_guard()).status == "stopping"
                assert first.wait(timeout=hang_guard()).status == "stopping"
            else:
                with padding.open("r+b") as file:
                    file.truncate(cap + 1)
                snap = env.writer.capacity.sample("timer")
                assert snap.used_bytes is not None and snap.used_bytes > cap
                assert not env.writer.capacity.admits_raw()
                with padding.open("r+b") as file:
                    file.truncate(cap - used - (1 << 20))
        finally:
            release.set()
            if closer is not None:
                closer.join(timeout=hang_guard())
                assert not closer.is_alive()
        if end != "shutdown":
            assert first.wait(timeout=hang_guard()).status == "available"
        if end in ("cancel", "timer"):
            assert queued.wait(timeout=hang_guard()).status == "available", "soft-cap latch must not revoke ADMIT"
        elif end == "owner_loss":
            # The deleted owner's capture leaves with its session: no content and no terminal row.
            assert env.server.wait_idle(timeout=hang_guard())
            assert durable_terminal(env.home, other_owner, "queued") is None
            assert replacement.wait(timeout=hang_guard()).status == "available"
        assert env.server.wait_idle(timeout=hang_guard())
        assert reserved() == 0
        health = env.server.health_snapshot
        assert health["raw_credits"] == 0
        assert 0 < health["raw_credits_high_water"] <= 32


@pytest.mark.parametrize("cut", ["cancel", "disconnect", "no_progress"])
def test_partial_upload_write_purges_and_reuses_child(tmp_path, monkeypatch, cut):
    """A client stuck in a partial upload write keeps its own terminal; the receiver keeps nothing."""
    import socket

    from zeta.telemetry import capture_client as client
    from zeta.telemetry.receiver import _raw_spool

    paused, release, blocked = threading.Event(), threading.Event(), threading.Event()
    send_frame = client._CancellableStream.send_frame
    send = socket.socket.send
    append = _raw_spool.RawSpool.append
    peer = None
    written = 0

    def send_with_small_buffer(stream, frame, data, **kwargs):
        nonlocal peer
        if frame == client.FrameType.UPLOAD_CHUNK and len(data) > 4096 and not release.is_set():
            assert paused.wait(hang_guard()), "receiver did not stop reading the upload"
            stream._sock.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 4096)
            assert stream._sock.getsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF) < len(data)
            peer = stream._sock
        return send_frame(stream, frame, data, **kwargs)

    def observe_send(sock, data, *args):
        nonlocal written
        try:
            count = send(sock, data, *args)
        except BlockingIOError:
            if sock is peer:
                blocked.set()
            raise
        if sock is peer:
            written += count
        return count

    def stalled_append(spool, data):
        append(spool, data)
        if not paused.is_set():
            paused.set()
            assert release.wait(hang_guard()), "test did not release the receiver"

    monkeypatch.setattr(client._CancellableStream, "send_frame", send_with_small_buffer)
    monkeypatch.setattr(socket.socket, "send", observe_send)
    # test-contract: seam stall the receiver after the first sealed chunk so the client write blocks.
    monkeypatch.setattr(_raw_spool.RawSpool, "append", stalled_append)
    with _capture_env(tmp_path) as env:
        child = env.server._worker.process
        assert child is not None
        generation = env.server.generation
        prefix = b'{"safe":"'
        body = prefix + b"a" * (64 * 1024 - 2) + b'"}'
        lease = BytesBodyRef(body)
        handle = env.recorder.begin_final_body(
            env.owner, "partial", lease, _facts(len(body)), socket_path=env.socket_path,
            chunk_sizes=(len(prefix), 64 * 1024),
        )
        try:
            assert blocked.wait(hang_guard()), "peer never blocked during its chunk write"
            assert peer is not None and 0 < written < 64 * 1024, "no actual partial write"
            assert env.server.ledger.snapshot()["tracked_fd_count"] > 0
            assert env.server.health_snapshot["raw_credits"] == 16
            # test-contract: seam the admission owner's reservation total has no health field.
            assert env.server._admission.reserved == 2 * len(body)
            if cut == "cancel":
                handle.cancel()
            elif cut == "disconnect":
                peer.shutdown(socket.SHUT_RDWR)
            outcome = handle.wait(timeout=hang_guard())
            assert outcome.attempt_id == "partial"
            assert outcome.status == ("cancelled" if cut == "cancel" else "connection_lost")
            assert lease.released
        finally:
            release.set()
        assert env.server.wait_idle(timeout=hang_guard())
        _assert_zero_spools(env)
        assert env.server._admission.reserved == env.server.health_snapshot["raw_credits"] == 0
        assert _row_counts(env.home) == (0, 0, 0, 0)

        retry = BytesBodyRef(b'{"safe":"reuse"}')
        result = env.recorder.begin_final_body(
            env.owner, "reuse", retry, _facts(retry.total_bytes), socket_path=env.socket_path,
        ).wait(timeout=hang_guard())
        assert (result.attempt_id, result.status) == ("reuse", "available")
        _assert_zero_spools(env)
        assert env.server.generation == generation
        assert env.server._worker.process is child and child.poll() is None
        assert _row_counts(env.home) == (1, 1, 1, 1)
        # Both sides record a pre-cut failure; the first non-``available`` row wins. A cancel
        # mid-frame closes the socket, so the receiver may have observed only EOF.
        observed = {outcome.status, "connection_lost"}
        with closing(sqlite3.connect(database_path(env.home))) as db:
            rows = db.execute("SELECT attempt,status FROM capture_terminals WHERE attempt='partial'").fetchall()
        assert len(rows) == 1 and rows[0][1] in observed, rows


@pytest.mark.parametrize("phase", ["upload_chunk", "pass2_scalar_staged"])
def test_shutdown_aborts_in_flight_pass_and_flushes_accepted_controls(tmp_path, monkeypatch, phase):
    import socket
    from concurrent.futures import ThreadPoolExecutor
    from contextlib import ExitStack

    from zeta.telemetry.capture_client import (
        FrameType,
        decode_json_payload,
        encode_frame,
        pack_chunk_payload,
        recv_frame,
        send_json_frame,
    )
    from zeta.telemetry.receiver import _raw_spool

    in_pass, at_admission, control_accepted = (threading.Event() for _ in range(3))
    resume_capture, resume_control, writer_closing = (threading.Event() for _ in range(3))
    append = _raw_spool.RawSpool.append

    def observed_append(spool, data):
        append(spool, data)
        if phase == "upload_chunk":
            in_pass.set()

    # test-contract: seam observe the receiver sealing the upload's first chunk.
    monkeypatch.setattr(_raw_spool.RawSpool, "append", observed_append)

    def fault(point, info):
        if point == phase:
            in_pass.set()
            assert resume_capture.wait(hang_guard())
        elif point == "after_hello" and info["attempt_id"] == "late":
            at_admission.set()
            assert resume_capture.wait(hang_guard())
        elif point == "before_control_transaction" and info["action"] == "batch":
            control_accepted.set()
            assert resume_control.wait(hang_guard())

    with _capture_env(tmp_path, fault_hook=fault) as env, ThreadPoolExecutor(1) as pool, ExitStack() as peers:
        def read(peer, expected):
            kind, payload = recv_frame(peer)
            assert kind == expected
            return decode_json_payload(payload)

        def connect():
            peer = peers.enter_context(closing(socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)))
            peer.settimeout(hang_guard())
            peer.connect(str(env.socket_path))
            send_json_frame(peer, FrameType.INIT_LEASE_REQUEST, {})
            lease = read(peer, FrameType.INIT_LEASE)
            send_json_frame(peer, FrameType.CLIENT_HELLO, {
                "incarnation": lease["incarnation"], "token": lease["token"],
                "observed_generation": None, "history_mode": "new",
            })
            read(peer, FrameType.CLIENT_STATE)
            return peer, lease["incarnation"]

        body = b'{"value":"safe"}'
        facts = _facts(len(body))

        def hello(peer, attempt):
            send_json_frame(peer, FrameType.HELLO, {
                "owner_scope": "session",
                "source_session_id": env.owner.source_session_id,
                "source_incarnation_id": env.owner.source_incarnation_id,
                "attempt_id": attempt, "facts": facts.to_safe_dict(),
            })

        capture, _ = connect()
        late, _ = connect()
        controls, incarnation = connect()
        for peer in (capture, late):
            send_json_frame(peer, FrameType.CONTROL_DRAIN, {"watermark": 0})
            assert read(peer, FrameType.CONTROL_DRAIN_ACK) == {"watermark": 0}

        child = env.server._worker.process
        channel = env.server._worker.channel
        listener = env.server._listener
        assert child is not None and channel is not None and listener is not None
        put = env.writer._queue.put

        def observe_close(item, *args, **kwargs):
            result = put(item, *args, **kwargs)
            if item is None:
                writer_closing.set()
            return result

        def shutdown():
            env.server.close()
            env.writer.close()

        monkeypatch.setattr(env.writer._queue, "put", observe_close)
        try:
            hello(capture, "in-flight")
            read(capture, FrameType.ADMIT)
            send_json_frame(capture, FrameType.UPLOAD_BEGIN, {})
            capture.sendall(encode_frame(FrameType.UPLOAD_CHUNK, pack_chunk_payload(0, 0, body)))
            if phase == "pass2_scalar_staged":
                # The receiver owns this capture; its transform is held in pass 2.
                send_json_frame(capture, FrameType.UPLOAD_END, {"total_wire_bytes": len(body)})
                read(capture, FrameType.UPLOADED)
            # In the upload phase, deliberately never send UPLOAD_END.
            assert in_pass.wait(hang_guard()), f"no in-flight milestone for {phase}"
            hello(late, "late")
            assert at_admission.wait(hang_guard())
            send_json_frame(controls, FrameType.CONTROL_BATCH, {
                "incarnation": incarnation, "seq": 1, "final": False,
                "entries": [{"session": env.owner.source_session_id, "owner": env.owner.source_incarnation_id,
                             "attempt": "accepted-control", "status": "cancelled"}],
                "saturated_counters": {},
            })
            assert control_accepted.wait(hang_guard())
            assert env.server.ledger.snapshot()["tracked_fd_count"] > 0
            # test-contract: seam the admission owner's reservation total has no health field.
            assert env.server._admission.reserved == 2 * len(body)
            stopped = pool.submit(shutdown)
            for peer in (capture, late, controls):
                assert peer.recv(1) == b"", "shutdown must cut off peers before either gate is released"
            assert env.server.health_snapshot["state"] == "stopping"
            assert env.server.health_snapshot["raw_credits"] == (16 if phase == "upload_chunk" else 0)
            resume_capture.set()
            assert writer_closing.wait(hang_guard()), "shutdown waited for capture completion"
            assert child.poll() is not None
            assert not env.socket_path.exists()
            assert _row_counts(env.home) == (0, 0, 0, 0)
        finally:
            resume_capture.set()
            resume_control.set()
        stopped.result(timeout=hang_guard())

        _assert_zero_spools(env)
        assert channel.fileno() == listener.fileno() == -1
        assert env.server._wake_r == env.server._wake_w == -1
        assert not env.server._attempts and not env.server._pending and not env.server._connections
        assert env.server._admission.reserved == env.server.health_snapshot["raw_credits"] == 0
        assert env.server.health_snapshot["raw_credits_high_water"] == 16
        assert env.server.health_snapshot["active_streams"] == 0
        assert env.server.health_snapshot["shutdown_count"] == 1
        assert not env.writer._thread.is_alive()
        with closing(sqlite3.connect(database_path(env.home))) as db:
            # Every capture the receiver admitted, uploading or owned, gets ``stopping``.
            assert sorted(db.execute("SELECT attempt,status FROM capture_terminals").fetchall()) == [
                ("accepted-control", "cancelled"), ("in-flight", "stopping"),
            ]
            assert db.execute("SELECT incarnation,sequence FROM capture_commits").fetchall() == [
                (incarnation, (1).to_bytes(8)),
            ]


class _OutputPublication:
    """Own the one-shot gates at real publication milestones for this table."""

    def __init__(self, *stages: str) -> None:
        self._gates = {stage: (threading.Event(), threading.Event()) for stage in stages}
        self._lock = threading.Lock()

    @contextmanager
    def hold_after(self, stage: str) -> Iterator[bool]:
        gate = self._gates.get(stage)
        if gate is None:
            yield False
            return
        reached, release = gate
        with self._lock:
            first = not reached.is_set()
            reached.set()
        yield first
        if first and not release.wait(hang_guard()):
            raise TimeoutError(f"publication milestone not released: {stage}")

    def hold(self, stage: str) -> bool:
        with self.hold_after(stage) as held:
            return held

    def wait(self, stage: str) -> None:
        reached, _ = self._gates[stage]
        assert reached.wait(hang_guard()), f"publication milestone not reached: {stage}"

    def release(self, stage: str) -> None:
        _, release = self._gates[stage]
        release.set()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_exc: object) -> None:
        for stage in self._gates:
            self.release(stage)


@pytest.mark.parametrize("case", (
    "success", "cancel-before-open", "cancel-open-commit", "cancel-open-ack",
    "cancel-content-commit", "cancel-content-ack", "fail-before-open", "lose-open-ack",
    "fail-after-open-ack", "lose-content-ack", "fail-after-content-ack", "lose-terminal-ack",
    "fail-after-terminal-ack", "receiver-restart", "duplicate", "conflict", "process-loss",
    "receipt-only", "missing-reference", "corrupt-blob", "missing-payload", "owner-replaced",
))
def test_completed_attempt_output(tmp_path: Path, case: str, monkeypatch: pytest.MonkeyPatch) -> None:
    secret = "sk-" + "A" * 32
    first = {"disposition": "open", "value": {"group_id": "call-1", "attempt_ordinal": 0}, "record_ordinal": 0}
    second = {"disposition": "accepted", "value": REDACTED_SECRET, "record_ordinal": 1}
    third = {"disposition": "accepted", "value": "two", "record_ordinal": 2}
    fourth = {"disposition": "accepted", "value": "three", "record_ordinal": 3}
    cancel = case.startswith("cancel-")
    terminal = "cancelled" if cancel else "success"
    cut = {
        "cancel-before-open": "before-open-send",
        "cancel-open-commit": "open-committed",
        "cancel-open-ack": "open-acknowledged",
        "cancel-content-commit": "content-committed",
        "cancel-content-ack": "content-acknowledged",
        "lose-open-ack": "open-committed",
        "lose-content-ack": "content-committed",
        "lose-terminal-ack": "terminal-committed",
        "process-loss": "content-committed",
    }.get(case)
    drop_ordinal = {"fail-before-open": 0, "fail-after-open-ack": 1, "fail-after-content-ack": 2}.get(case)
    open_cuts = {"before-open-send", "open-committed"}
    cancel_before_content = cancel and (cut in open_cuts or cut == "open-acknowledged")
    batch_final = not cancel and case != "fail-after-open-ack"
    stages = [cut] if cut is not None and cut not in {"open-acknowledged", "content-acknowledged"} else []
    if cancel:
        stages.append("before-terminal-send")
    if case == "process-loss":
        stages.append("open-committed")
    if case == "duplicate":
        stages.append("first-complete-send")
    if batch_final:
        stages.append("before-final-dequeue")
    publication = _OutputPublication(*stages)
    exchanges, acks = Queue(), Queue()
    send, exchange, commit = AttemptOutput._send, AttemptOutput._exchange, store.Writer.commit_output

    def fault(event, facts):
        if event == "after_commit_before_ack":
            stage = {"series-o0": "open-committed", "series-o1": "content-committed",
                     "series-o2": "terminal-committed"}.get(facts["attempt_id"])
            if stage is not None and publication.hold(stage) and case.startswith("lose-"):
                raise OSError("drop committed acknowledgement")

    def send_at_cut(output, rows, terminal):
        if output._ordinal == 0:
            publication.hold("before-open-send")
        if terminal is not None:
            publication.hold("before-terminal-send")
        result = send(output, rows, terminal)
        acks.put(result)
        return result

    send_frame = capture.send_json_frame

    def hold_first_complete(conn, kind, payload):
        if kind is not FrameType.COMPLETE:
            return send_frame(conn, kind, payload)
        # Keep the first handler in the wire send until the exact replay returns.
        with publication.hold_after("first-complete-send"):
            send_frame(conn, kind, payload)

    def exchange_frames(output, frame):
        result = exchange(output, frame)
        if result is None and case == "duplicate":
            exchanges.put(exchange(output, frame))
        if result is None and case == "conflict" and output._ordinal == 1:
            changed = encode_frame(FrameType.OUTPUT_BATCH, output._header(None, ordinal=1) + b'\n["different"]')
            exchanges.put(exchange(output, changed))
        return result

    def disconnect_before_commit(writer, item):
        if (isinstance(item, content.OutputBatch) and item.ordinal == drop_ordinal
                or isinstance(item, content.OutputReceipt) and case == "fail-before-open"):
            raise OSError("disconnect before publication")
        result = commit(writer, item)
        if isinstance(item, content.OutputReceipt):
            exchanges.put("receipt")
        return result

    # test-contract: seam cut the actual sender and receiver exchanges, not the readiness reader.
    monkeypatch.setattr(AttemptOutput, "_send", send_at_cut)
    monkeypatch.setattr(AttemptOutput, "_exchange", exchange_frames)  # test-contract: seam replay the exact wire frame
    monkeypatch.setattr(store.Writer, "commit_output", disconnect_before_commit)
    if case == "duplicate":
        monkeypatch.setattr(capture, "send_json_frame", hold_first_complete)  # test-contract: seam hold after wire ACK

    with (
        _capture_env(tmp_path, fault_hook=fault, max_bytes=1 if case == "receipt-only" else MAX_BYTES) as env,
        ExitStack() as stack,
        publication,
    ):
        def read():
            return reader.completed_attempt_output(env.home, env.owner, "series")

        def open_only():
            assert read() == ("unavailable", None)

        def available(terminal, reason, *records):
            result = read()
            assert result == ("available", content.CompletedAttemptOutput(
                terminal, tuple(content.validate_canonical_v2_bytes(canonicalize(row).data) for row in records), reason,
            ))
            assert secret not in repr(result)
            _inspect_no_secret_leak(env.telemetry_dir, None, (secret.encode(),))

        def restart(listen):
            env.server.close()
            env.writer.close()
            writer = store.Writer(database_path(env.home))
            writer.start()
            stack.callback(writer.close)
            if listen:
                server = CaptureServer(env.telemetry_dir, writer, home=env.home, socket_path=env.socket_path)
                server.start()
                stack.callback(server.close)

        def ack(reason=None):
            assert acks.get(timeout=hang_guard()) == reason

        open_only()
        if case == "process-loss":
            code = """
import sys, threading
from pathlib import Path
from zeta.telemetry.capture_client import CaptureFacts
from zeta.telemetry.recorder import ObservationRecorder
recorder = ObservationRecorder.capture(Path(sys.argv[1]), 'session')
facts = CaptureFacts('POST', 'messages', 'application/json', 'v2', 0, 'session', 0, 'call-1')
output = recorder.begin_attempt_output('series', facts, socket_path=Path(sys.argv[2]))
sys.stdin.buffer.read(1)
output.observe('accepted', 'one sk-' + 'A' * 32)
threading.Event().wait(30)
"""
            with subprocess.Popen([sys.executable, "-c", code, str(env.home), str(env.socket_path)], stdin=subprocess.PIPE) as child:
                try:
                    publication.wait("open-committed")
                    open_only()
                    publication.release("open-committed")
                    child.stdin.write(b"+")
                    child.stdin.flush()
                    publication.wait("content-committed")
                    open_only()
                finally:
                    child.kill()
                    child.wait(timeout=hang_guard())
            publication.release("content-committed")
            restart(listen=False)
            available("process_lost", "process_lost", first, second)
            return

        output = env.recorder.begin_attempt_output("series", _facts(0), socket_path=env.socket_path)
        assert output is not None
        stack.callback(output.finish, terminal)

        def observe_cut(stage):
            publication.wait(stage)
            open_only()
            if cancel:
                output.finish(terminal)
            publication.release(stage)

        def observe_after_ack(stage, *, cancellation_queued):
            if cut == stage:
                output.finish(terminal)
            if cancellation_queued:
                # An ACK confirms a commit but cannot fence the next send.
                publication.wait("before-terminal-send")
            open_only()

        if cut in open_cuts:
            observe_cut(cut)
        if case == "receipt-only":
            output.finish(terminal)
            ack("capacity_refused")
            assert exchanges.get(timeout=hang_guard()) == "receipt"
            available(terminal, "capacity_refused")
            return
        if case == "fail-before-open":
            ack("receiver_unavailable")
            output.finish(terminal)
            open_only()
            return

        ack()
        if case == "duplicate":
            assert exchanges.get(timeout=hang_guard()) is None
            publication.wait("first-complete-send")
            publication.release("first-complete-send")
        observe_after_ack("open-acknowledged", cancellation_queued=cancel_before_content)
        if not cancel_before_content:
            output.observe("accepted", f"one {secret}")
            if cut == "content-committed":
                observe_cut(cut)
            ack("receiver_unavailable" if case == "fail-after-open-ack" else None)
            observe_after_ack("content-acknowledged", cancellation_queued=cancel)
            if case in {"conflict", "duplicate"}:
                assert exchanges.get(timeout=hang_guard()) == ("redacted_conflict" if case == "conflict" else None)
            if case == "receiver-restart":
                restart(listen=True)
                open_only()

        if batch_final:
            # Queue the final record and finish together before the worker can dequeue them.
            pause = _WRITER.submit(publication.hold, "before-final-dequeue")
            publication.wait("before-final-dequeue")
            output.observe("accepted", "two")
            output.observe("accepted", "three")
            output.finish(terminal)
            publication.release("before-final-dequeue")
            assert pause.result(timeout=hang_guard())
        else:
            output.finish(terminal)
        output.finish("transport_error")  # duplicate finish cannot replace the first terminal
        if cancel:
            publication.release("before-terminal-send")
        expected = (first,) if cancel_before_content else (first, second)
        if case in {"fail-after-open-ack", "fail-after-content-ack"}:
            if case == "fail-after-content-ack":
                ack("receiver_unavailable")
            assert exchanges.get(timeout=hang_guard()) == "receipt"
            available(terminal, "receiver_unavailable", *(expected if case == "fail-after-content-ack" else (first,)))
        else:
            if not cancel:
                expected += (third, fourth)
            if cut == "terminal-committed":
                publication.wait(cut)
                available(terminal, None, *expected)
                publication.release(cut)
            ack()
            if case == "duplicate":
                assert exchanges.get(timeout=hang_guard()) is None
            if case == "fail-after-terminal-ack":
                env.server.close()
                env.writer.close()
            available(terminal, None, *expected)

        if case in {"missing-reference", "missing-payload", "corrupt-blob"}:
            # Damage a later batch to prove the validated prefix is not returned.
            key = "SELECT blob_hash FROM output_refs WHERE group_id='series' AND ordinal=1"
            with closing(sqlite3.connect(database_path(env.home))) as db, db:
                if case == "missing-reference":
                    db.execute("DELETE FROM output_refs WHERE group_id='series' AND ordinal=1")
                elif case == "missing-payload":
                    db.execute(f"DELETE FROM content_v2_payloads WHERE hash=({key})")
                else:
                    db.execute(f"UPDATE content_v2_payloads SET content=zeroblob(length(content)) WHERE hash=({key})")
            failure = read()  # one synchronous call; no poll, deadline, or producer recovery
            reason = "advertised_content_corrupt_or_unreadable" if case == "corrupt-blob" else "advertised_content_missing"
            assert failure == ("terminal_failure", content.CompletedAttemptOutputFailure(reason))
            assert not hasattr(failure.content, "records")
        if case == "owner-replaced":
            replacement = _delete_owner(env.home, replace=True)
            assert read() == ("deleted", None)
            assert reader.completed_attempt_output(env.home, replacement, "series") == ("unavailable", None)


@pytest.mark.parametrize("overflow", [False, True])
def test_attempt_output_closes_scalar_before_redaction(tmp_path: Path, overflow: bool) -> None:
    opened = threading.Event()
    sealed = threading.Event()
    terminal_receipts = 0

    def fault(event: str, facts: dict[str, object]) -> None:
        nonlocal terminal_receipts
        if event == "after_commit_before_ack":
            if facts["attempt_id"] == "attempt-o0":
                opened.set()
            if facts["attempt_id"] == "attempt-o1":
                terminal_receipts += 1
                if terminal_receipts == 1:
                    raise OSError("fixture drops reply after terminal commit")
                sealed.set()

    with _capture_env(tmp_path, fault_hook=fault) as env:
        attempt = env.recorder.begin_attempt_output("attempt", _facts(0), socket_path=env.socket_path)
        assert attempt is not None
        try:
            assert opened.wait(hang_guard())
            attempt.scalar_delta(("text",), "sk-")
            attempt.scalar_delta(("text",), "A" * (70_000 if overflow else 32))
            assert reader.completed_attempt_output(env.home, env.owner, "attempt").status == "unavailable"
        finally:
            attempt.finish("cancelled")
        attempt.finish("success")
        assert sealed.wait(hang_guard())
        row = reader.completed_attempt_output(env.home, env.owner, "attempt")
        assert row.status == "available"
        assert row.content.terminal == "cancelled"
        _, record = row.content.records
        scalar = {key: value for _, key, value in _v2_obj_map(record)}
        value = {key: value for _, key, value in _v2_obj_map(scalar["value"])}
        if overflow:
            assert scalar["incomplete_reason"] == "telemetry_record_budget"
            assert "text" not in value
        else:
            assert value["text"] == REDACTED_SECRET
        with closing(sqlite3.connect(database_path(env.home))) as db:
            assert db.execute("SELECT terminal,next_ordinal FROM output_attempts").fetchall() == [("cancelled", 2)]


def test_attempt_output_progress_does_not_take_input_admission(tmp_path: Path) -> None:
    held = threading.Event()
    release = threading.Event()
    output_committed = threading.Event()

    def fault(event: str, facts: dict[str, object]) -> None:
        if event == "after_finalize_before_commit" and facts["attempt_id"] == "first":
            held.set()
            if not release.wait(hang_guard()):
                raise TimeoutError("input gate was not released")
        if event == "after_commit_before_ack" and facts["attempt_id"] == "first-o0":
            output_committed.set()

    with _capture_env(tmp_path, fault_hook=fault) as env:
        body = b'{"input":"safe"}'
        first = env.recorder.begin_final_body(
            env.owner, "first", BytesBodyRef(body), _facts(len(body)), socket_path=env.socket_path,
        )
        output = env.recorder.begin_attempt_output("first", _facts(len(body)), socket_path=env.socket_path)
        assert output is not None
        try:
            assert held.wait(hang_guard())
            second = env.recorder.begin_final_body(
                env.owner, "replay", BytesBodyRef(body), _facts(len(body), attempt_ordinal=1),
                socket_path=env.socket_path,
            )
            assert output_committed.wait(hang_guard()), "output must commit while input transform is held"
        finally:
            output.finish("transport_error")
            release.set()
        assert first.wait(timeout=hang_guard()).status == "available"
        assert second.wait(timeout=hang_guard()).status == "available"


@contextmanager
def _hold_output_slots(env, refusal):
    held = []
    try:
        if refusal == "active":
            for index in range(16):
                attempt = env.recorder.begin_attempt_output(f"held-{index}", _facts(0), socket_path=env.socket_path)
                assert attempt is not None
                held.append(attempt)
        yield
    finally:
        for attempt in held:
            attempt.finish("cancelled")


@pytest.mark.parametrize(("refusal", "reason"), [("active", "output_active_limit"), ("cap", "capacity_refused")])
def test_attempt_output_refusal_keeps_scalar_receipt(tmp_path: Path, refusal: str, reason: str) -> None:
    sealed = threading.Event()
    replies = 0

    def fault(event: str, facts: dict[str, object]) -> None:
        nonlocal replies
        if event == "after_commit_before_ack" and facts["attempt_id"] == "refused-receipt":
            replies += 1
            if replies == 1:
                raise OSError("drop first receipt acknowledgement")
            sealed.set()

    with _capture_env(tmp_path, max_bytes=1 if refusal == "cap" else MAX_BYTES, fault_hook=fault) as env:
        if refusal == "cap":
            assert not env.writer.capacity.admits_raw()
        stale_owner = _make_owner(env.home, "stale")
        stale_recorder = SettlingRecorder(ObservationRecorder.for_owner(env.home, stale_owner))
        replacement = _delete_owner(env.home, "stale", replace=True)
        with _hold_output_slots(env, refusal):
            attempt = env.recorder.begin_attempt_output("refused", _facts(0), socket_path=env.socket_path)
            assert attempt is not None, "content admission must not erase an actual attempt"
            attempt.observe("accepted", "must-not-persist-refused-output")
            attempt.finish("cancelled")
            attempt.finish("success")
            assert sealed.wait(hang_guard()), "refused content must still commit and replay a scalar terminal receipt"
            stale = stale_recorder.begin_attempt_output("stale", _facts(0), socket_path=env.socket_path)
            assert stale is not None
            stale.finish("success")
            # A second receipt through the same worker fences the stale send.
            sealed.clear()
            fence = env.recorder.begin_attempt_output("refused", _facts(0), socket_path=env.socket_path)
            assert fence is not None
            fence.finish("cancelled")
            assert sealed.wait(hang_guard())
            assert reader.completed_attempt_output(env.home, env.owner, "refused") == (
                "available", content.CompletedAttemptOutput("cancelled", (), reason),
            )
            assert reader.completed_attempt_output(env.home, replacement, "stale").status == "unavailable"
            with closing(sqlite3.connect(database_path(env.home))) as db:
                assert db.execute("SELECT group_id,terminal FROM output_attempts WHERE group_id IN ('refused','stale')").fetchall() == [
                    ("refused", "cancelled"),
                ]
                assert db.execute("SELECT blob_hash FROM output_refs WHERE group_id='refused'").fetchall() == []
            _inspect_no_secret_leak(env.telemetry_dir, None, (b"must-not-persist-refused-output",))
            assert env.server.health_snapshot["raw_credits_high_water"] == 0


@pytest.mark.parametrize("acp", [False, True], ids=["provider", "acp"])
def test_attempt_output_process_loss_keeps_only_durable_progress(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, acp: bool,
) -> None:
    opened = threading.Event()
    swept = threading.Event()
    step = content.Sweep.step

    def signal_sweep(sweep: content.Sweep, db: sqlite3.Connection) -> bool:
        done = step(sweep, db)
        if done:
            swept.set()
        return done

    groups = set()

    def fault(event: str, facts: dict[str, object]) -> None:
        batch = str(facts["attempt_id"]) if event == "after_commit_before_ack" else ""
        if batch.endswith("-o0"):
            groups.add(batch.removesuffix("-o0"))
            if len(groups) == (2 if acp else 1):
                opened.set()

    child_code = """
import sys, threading
from pathlib import Path
from queue import Queue
from zeta.telemetry.capture_client import CaptureFacts
from zeta.telemetry.recorder import ObservationRecorder
recorder = ObservationRecorder.capture(Path(sys.argv[1]), 'session')
facts = CaptureFacts('POST', 'messages', 'application/json', 'v2', 0, 'session', 0, 'call')
output = recorder.begin_attempt_output('lost', facts, socket_path=Path(sys.argv[2]))
output.scalar_delta(('text',), 'password=UNRESOLVED')
threading.Event().wait(30)
"""
    fixture = Path(__file__).parents[1] / "fixtures" / "acp_agent.py"
    if acp:
        child_code = """
import asyncio, sys
from pathlib import Path
from zeta.acp.config import ACPAgentConfig
from zeta.acp.session import ACPSession
from zeta.telemetry.recorder import ObservationRecorder
async def approve(_operation, _signal):
    await asyncio.Event().wait()
async def commit(_record):
    pass
async def main():
    home = Path(sys.argv[1])
    directory = (home / 'sessions/session/agents/1').resolve()
    directory.mkdir(parents=True)
    session = ACPSession(directory, approve, recorder=ObservationRecorder.capture(home, 'session'))
    await session.start(ACPAgentConfig(sys.executable, (sys.argv[3], 'controls-telemetry')),
                        str(directory), 'session:1', 'agy', commit)
    await session.prompt('fixture task', lambda _: None, lambda _: None)
asyncio.run(main())
"""
    with _capture_env(tmp_path, fault_hook=fault, use_default_socket=acp) as env:
        child = subprocess.Popen([sys.executable, "-c", child_code, str(env.home), str(env.socket_path), str(fixture)])
        try:
            assert opened.wait(hang_guard()), "each series must publish a durable open batch before process loss"
            for group in groups:
                state = reader.attempt_output_state(env.home, env.owner, group).content
                assert state["batches"] >= 1 and state["terminal"] is None
        finally:
            child.kill()
            child.wait(timeout=hang_guard())
        monkeypatch.setattr(content.Sweep, "step", signal_sweep)
        env.writer.request_owner_purge()
        assert swept.wait(hang_guard())
        env.server.close()
        env.writer.close()
        restarted = store.Writer(database_path(env.home))
        restarted.start()
        try:
            assert len(groups) == (2 if acp else 1)
            outputs = _read_completed_outputs(env, groups)
            activity_kinds = []
            for output in outputs.values():
                assert (output.terminal, output.incomplete_reason) == ("process_lost", "process_lost")
                if acp:
                    kind, _, _ = _activity_details(output)
                    activity_kinds.append(kind)
                else:
                    [record] = output.records
                    assert {k: v for _, k, v in _v2_obj_map(record)}["disposition"] == "open"
            if acp:
                assert sorted(activity_kinds) == ["acp_process", "acp_prompt"]
            with closing(sqlite3.connect(database_path(env.home))) as db:
                assert set(db.execute("SELECT group_id,terminal,incomplete_reason FROM output_attempts")) == {
                    (group, "process_lost", "process_lost") for group in groups
                }
        finally:
            restarted.close()


@pytest.mark.parametrize("mebibytes", (2, 16))
@pytest.mark.parametrize("provider", ("anthropic", "codex"))
async def test_attempt_output_large_tool_record_parser_parity(tmp_path: Path, mebibytes: int, provider: str) -> None:
    from tests.test_codex import tool_stream

    argument = {"body": "x" * (mebibytes << 20)}
    tool_json = json.dumps(argument)
    if provider == "codex":
        records = tool_stream(arguments_done=tool_json)
        decode = codex._decode_response
    else:
        decode = anthropic._decode_response
        records = [
            {"type": "message_start", "message": {"id": "msg", "model": "test", "role": "assistant", "usage": {}}},
            {"type": "content_block_start", "index": 0, "content_block": {"type": "tool_use", "id": "call", "name": "read", "input": {}}},
            {"type": "content_block_delta", "index": 0, "delta": {"type": "input_json_delta", "partial_json": tool_json}},
            {"type": "content_block_stop", "index": 0},
            {"type": "message_delta", "delta": {"stop_reason": "tool_use"}},
            {"type": "message_stop"},
        ]
    wire = b"".join(b"data: " + json.dumps(record).encode() + b"\n\n" for record in records)

    async def parse(observation):
        events = []
        tracemalloc.start()
        try:
            async for event in decode(httpx.Response(200, content=wire), observation=observation):
                if observation is not None:
                    observation.event(event)
                normalized = event.to_dict()
                normalized["data"] = {
                    k: v for k, v in event.data.items() if k not in {"stream_started_at", "max_progress_gap_s"}
                }
                events.append(normalized)
            return events, tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()

    with _capture_env(tmp_path) as env:
        baseline, parser_peak = await parse(None)
        attempt = env.recorder.begin_attempt_output("large", _facts(0), socket_path=env.socket_path)
        assert attempt is not None
        try:
            observed, observed_peak = await parse(attempt)
        finally:
            attempt.finish("success")
        assert observed == baseline
        assert observed[-1]["type"] == "message_end"
        assert observed_peak - parser_peak <= 1024 * 1024


@pytest.fixture
def output_attempt_ids(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    attempts: list[str] = []
    begin_attempt_output = ObservationRecorder.begin_attempt_output
    begin_activity = ObservationRecorder.begin_activity

    def observe_attempt(recorder, attempt, facts, **kwargs):
        output = begin_attempt_output(recorder, attempt, facts, **kwargs)
        attempts.append(output.attempt_id)
        return output

    def observe_activity(recorder, series, identity):
        output = begin_activity(recorder, series, identity)
        attempts.append(output.attempt_id)
        return output

    # test-contract: seam capture the exact ID of each recorder-owned output.
    monkeypatch.setattr(ObservationRecorder, "begin_attempt_output", observe_attempt)
    monkeypatch.setattr(ObservationRecorder, "begin_activity", observe_activity)
    return attempts


async def _fence_output_writer() -> None:
    # After finish, the single FIFO worker has all publication work ahead of this fence.
    fence = _WRITER.submit(lambda: None)
    await asyncio.to_thread(fence.result, timeout=hang_guard())


@pytest.mark.parametrize(("provider", "reason"), (
    ("anthropic", None), ("anthropic", "decode_ambiguity"), ("anthropic", "eof_ambiguity"),
    ("anthropic", "escaped_key"),
    ("codex", None), ("ollama", None), ("ollama", "product_record_limit"),
    ("raw", None), ("raw", "undecodable"),
))
async def test_malformed_provider_output_retains_only_redacted_record(
    tmp_path: Path, provider: str, reason: str | None, output_attempt_ids: list[str],
) -> None:
    secret = "sk-" + "A" * 32
    payload = f"invalid with {secret}".encode()
    if reason == "decode_ambiguity":
        payload += " \ufffd".encode()
    elif reason == "undecodable":
        payload += b" \xff"
    elif reason == "product_record_limit":
        payload = payload.ljust(ollama.OLLAMA_MAX_STREAM_LINE_BYTES, b"x") + b" beyond-limit"
    elif reason == "escaped_key":
        # A truncated frame whose sensitive key is \u-escaped: only the key marks the value secret.
        secret = "hunter2hunter2"
        payload = b'{"pass\\u0077ord":"' + secret.encode() + b'"'
    wire = payload + b"\n" if provider == "ollama" else b"data: " + payload + b"\n\n"
    if reason == "eof_ambiguity":
        wire = wire.removesuffix(b"\n\n")  # no line or event delimiter before EOF
    raw_created = b'data: {"type":"response.created"}\n\n'
    if provider == "raw":
        wire = raw_created + wire
    async def chunks():
        yield wire

    with _capture_env(tmp_path) as env:
        if provider == "ollama":
            async with httpx.AsyncClient(transport=httpx.MockTransport(lambda _: httpx.Response(200, content=wire))) as client:
                backend = ollama.OllamaBackend(client=client)
                with (
                    logical_call_scope(recorder=env.recorder, logical_owner_class="session", socket_path=env.socket_path),
                    pytest.raises(
                        ollama.OllamaError,
                        match="stream line exceeded" if reason == "product_record_limit" else "malformed JSON",
                    ),
                ):
                    async for _ in backend._complete_once((), ()):
                        pytest.fail("malformed records must not publish product events")
        else:
            output = env.recorder.begin_attempt_output("malformed", _facts(0), socket_path=env.socket_path)
            assert output is not None
            try:
                if provider == "raw":
                    stream, error = validated_sse(chunks(), output), InvalidResponses
                else:
                    decode, error = (
                        (anthropic._decode_response, anthropic.AnthropicStreamError)
                        if provider == "anthropic" else (codex._decode_response, codex.CodexStreamError)
                    )
                    stream = decode(httpx.Response(200, content=wire), observation=output)
                if provider == "raw":
                    assert await anext(stream) == raw_created
                with pytest.raises(error):
                    async for _ in stream:
                        pytest.fail("malformed records must not publish product events")
            finally:
                output.finish("frame_rejected")
        [attempt] = output_attempt_ids
        await _fence_output_writer()
        result = await asyncio.to_thread(reader.completed_attempt_output, env.home, env.owner, attempt)
        assert result.status == "available", result
        assert result.content.terminal == ("transport_error" if provider == "ollama" else "frame_rejected")
        records = [{k: v for _, k, v in _v2_obj_map(record)} for record in result.content.records]
        [rejected] = [record for record in records if record.get("disposition") == "rejected"]
        if provider == "raw":
            [accepted] = [record for record in records if record.get("disposition") == "raw"]
            assert accepted["record_ordinal"] < rejected["record_ordinal"]
        value = rejected["value"]
        assert REDACTED_SECRET in value
        assert secret[3:] not in value
        assert len(value.encode()) <= 64 * 1024
        if reason == "product_record_limit":
            assert "beyond-limit" not in value
        incomplete = None if reason == "escaped_key" else reason
        assert rejected.get("content_incomplete", False) is (incomplete is not None)
        assert rejected.get("incomplete_reason") == incomplete


def test_attempt_output_links_durable_assistant_identity_without_omitting_blob(tmp_path: Path) -> None:
    linked = threading.Event()

    def fault(event: str, facts: dict[str, object]) -> None:
        if event == "after_commit_before_ack" and facts["attempt_id"] == "accepted-link":
            linked.set()

    from zeta.storage_format import advance

    with _capture_env(tmp_path, fault_hook=fault) as env:
        advance(env.home, expected_epoch=0)
        with ConversationStore(env.home / "sessions", session_id="session", cwd=tmp_path) as history:
            result = history.append_message_with_approval_requests(
                Message(MessageRole.ASSISTANT, [TextContent("assistant fixture")]),
            )
        output = env.recorder.begin_attempt_output("accepted", _facts(0), socket_path=env.socket_path)
        assert output is not None
        output.observe("accepted", "assistant fixture")
        output.finish("success")
        output.link_transcript(result)
        assert linked.wait(hang_guard())
        value = result.to_dict()
        source = content.SourceValue(env.owner, None, result.seq, result.id, value)

        def load(ref: content.TranscriptRef):
            assert (ref.entry_seq, ref.entry_id, ref.expected_redacted_hash) == (result.seq, result.id, canonicalize(value).hash)
            return source

        assert reader.attempt_output_link(env.home, env.owner, "accepted", load).status == "available"
        for wrong in (
            replace(source, entry_seq=result.seq + 1),
            replace(source, entry_id="wrong"),
            replace(source, value={"changed": True}),
        ):
            assert reader.attempt_output_link(env.home, env.owner, "accepted", lambda _, wrong=wrong: wrong) == ("hash_mismatch", None)
        assert reader.completed_attempt_output(env.home, env.owner, "accepted").status == "available"



@pytest.mark.parametrize("terminal", ("success", "transport_error", "cancelled", "generator_closed", "compaction", "reconciliation", "retry"))
@pytest.mark.platform
async def test_ollama_terminal_retains_accepted_output(
    tmp_path: Path, terminal: str, output_attempt_ids: list[str],
) -> None:
    from zeta.compaction import CompactionPolicy, SummaryCompletionError
    from zeta.core.context_parts.admission import SessionRequestAdmission
    from zeta.memory.provider import complete_reconciliation
    from zeta.providers.completion import CompletionRetryBudget
    from zeta.telemetry.owner import ProjectOwner

    owner_failure = terminal in {"compaction", "reconciliation"}
    paused = asyncio.Event()
    requests = 0
    expect_attempts = 2 if terminal == "retry" else 1

    class ProviderStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield b'{"message":{"content":"accepted prefix"}}\n'
            if terminal == "transport_error" or terminal == "retry" and requests == 1:
                raise httpx.ReadError("fixture disconnect")
            if owner_failure:
                yield b'{"message":{"content":42}}\n'
                return
            if terminal == "cancelled":
                paused.set()
                await asyncio.wait_for(asyncio.Event().wait(), hang_guard())
            yield b'{"message":{"content":""},"done":true}\n'

    async def pull(backend, env):
        with logical_call_scope(recorder=env.recorder, logical_owner_class="session", socket_path=env.socket_path):
            stream = backend._complete_once((), ())
            try:
                await anext(stream)
                assert (await anext(stream)).delta == "accepted prefix"
                if terminal == "transport_error":
                    with pytest.raises(ollama.OllamaError, match="fixture disconnect"):
                        await anext(stream)
                elif terminal == "cancelled":
                    task = asyncio.create_task(anext(stream))
                    try:
                        await asyncio.wait_for(paused.wait(), hang_guard())
                    finally:
                        task.cancel()
                        with pytest.raises(asyncio.CancelledError):
                            await asyncio.wait_for(task, hang_guard())
                elif terminal == "success":
                    async for _ in stream:
                        pass
            finally:
                await stream.aclose()

    def upstream(_request):
        nonlocal requests
        requests += 1
        return httpx.Response(200, stream=ProviderStream())

    with _capture_env(tmp_path) as env:
        owner = ProjectOwner.for_project("fixture") if terminal in {"reconciliation", "retry"} else env.owner
        async with httpx.AsyncClient(transport=httpx.MockTransport(upstream)) as client:
            backend = ollama.OllamaBackend(client=client)
            admission = SessionRequestAdmission(
                estimate=lambda *_: 0, budget=lambda: 4096, begin_attempt=lambda *_: None,
                backend=backend, inference_span=lambda _: None,
            )
            if owner_failure:
                if terminal == "compaction":
                    with (
                        logical_call_scope(recorder=env.recorder, logical_owner_class="session", socket_path=env.socket_path),
                        pytest.raises(SummaryCompletionError),
                    ):
                        await CompactionPolicy(backend)._complete_source_once(
                            "fixture", backend=None, on_success=None, on_usage=None, on_retry=None, retry=False,
                        )
                else:
                    with pytest.raises(RuntimeError, match="not a string"):
                        await complete_reconciliation(
                            backend, "fixture", CompletionRetryBudget(), admission=admission,
                            project_id="fixture",
                            capture_home=env.home, capture_socket_path=env.socket_path,
                        )
            elif terminal == "retry":
                response = await complete_reconciliation(
                    backend, "fixture", CompletionRetryBudget(), admission=admission,
                    project_id="fixture",
                    capture_home=env.home, capture_socket_path=env.socket_path,
                )
                assert response.text == "accepted prefix"
            else:
                await pull(backend, env)
        assert len(output_attempt_ids) == len(set(output_attempt_ids)) == expect_attempts
        await _fence_output_writer()

        records_by_terminal = {}
        for attempt in output_attempt_ids:
            result = await asyncio.to_thread(reader.completed_attempt_output, env.home, owner, attempt)
            assert result.status == "available", result
            records = [{k: v for _, k, v in _v2_obj_map(record)} for record in result.content.records]
            [scalar] = [record for record in records if record.get("disposition") == "scalar"]
            assert {k: v for _, k, v in _v2_obj_map(scalar["value"])}["text"] == "accepted prefix"
            records_by_terminal[result.content.terminal] = (attempt, records)
        if terminal == "retry":
            assert set(records_by_terminal) == {"success", "transport_error"}
            _, records = records_by_terminal["success"]
            [replay] = [row["value"] for row in records if row.get("disposition") == "replay"]
            assert {k: v for _, k, v in _v2_obj_map(replay)} == {
                "previous_attempt": records_by_terminal["transport_error"][0], "assistant_reset": True,
            }
        else:
            assert set(records_by_terminal) == {"transport_error" if owner_failure else terminal}


def _read_completed_outputs(env: _CaptureEnv, attempts: Iterable[str]) -> dict[str, content.CompletedAttemptOutput]:
    outputs = {}
    for attempt in attempts:
        result = reader.completed_attempt_output(env.home, env.owner, attempt)
        assert result.status == "available", (attempt, result)
        outputs[attempt] = result.content
    return outputs


def _activity_details(output: content.CompletedAttemptOutput):
    records = [{key: value for _, key, value in _v2_obj_map(item)} for item in output.records]
    [opening] = [record for record in records if record["disposition"] == "open"]
    assert records[0] == opening
    opening_value = {key: value for _, key, value in _v2_obj_map(opening["value"])}
    return opening_value["activity"], output.terminal, records


@pytest.mark.asyncio
@pytest.mark.parametrize("capture", [False, True], ids=["capture-off", "capture-on"])
async def test_acp_and_tool_activity_is_ordered_redacted_and_purged_with_its_source(tmp_path, capture, output_attempt_ids):
    from types import SimpleNamespace

    from zeta.acp.config import ACPAgentConfig
    from zeta.acp.session import ACPSession
    from zeta.core.approval import ApprovalDecision
    from zeta.core.tool_dispatch import execute_owned_tool
    from zeta.protocol.types import ToolCall, ToolResult
    from zeta.telemetry import Telemetry

    class Registry:
        def is_mcp_tool(self, _name):
            return True

        async def execute(self, _call, **_options):
            return {"content": [{"type": "text", "text": "tool reply"}]}


    fixture = Path(__file__).parents[1] / "fixtures" / "acp_agent.py"
    with _capture_env(tmp_path, use_default_socket=True) as env:
        child = (env.home / "sessions" / "session" / "agents" / "1").resolve()
        child.mkdir(parents=True)
        config = ACPAgentConfig(sys.executable, (str(fixture), "controls-telemetry"))
        secret = "sk-" + "B" * 40

        async def approve(_operation, _signal):
            return ApprovalDecision.ALLOW

        async def commit(_record):
            pass

        recorder = env.recorder if capture else None
        loop = SimpleNamespace(tool_registry=Registry(), telemetry=Telemetry.disabled(), capture_recorder=recorder,
                               conversation_id="session:1", agent_profile="fixture")
        tool = await execute_owned_tool(loop, ToolCall("fixture-call", "example", {"count": 1}),
                                        lambda value, call_id: ToolResult(call_id, value["content"][0]["text"]))
        assert tool.content == "tool reply"
        session = ACPSession(child, approve, recorder=recorder)
        try:
            await session.start(config, str(child), "session:1", "agy", commit)
            result_secret = "sk-" + "C" * 40
            assert await session.prompt(f"inspect {secret}", lambda _: None, lambda _: None) == (
                "permission finished " + result_secret
            )
        finally:
            await session.close()
        assert len(output_attempt_ids) == len(set(output_attempt_ids)) == (3 if capture else 0)
        await _fence_output_writer()
        outputs = await asyncio.to_thread(_read_completed_outputs, env, output_attempt_ids)
        activities = {group: _activity_details(output) for group, output in outputs.items()}
        assert sorted((k, t, len(rows)) for k, t, rows in activities.values()) == ([
            ("acp_process", "closing", 3), ("acp_prompt", "success", 11), ("native_tool", "success", 3),
        ] if capture else [])
        if not capture:
            with closing(sqlite3.connect(database_path(env.home))) as db:
                assert tuple(db.execute(f"SELECT count(*) FROM {table}").fetchone()[0]
                             for table in ("output_attempts", "output_refs", "content_blobs")) == (0, 0, 0)
            return
        for _, _, rows in activities.values():
            ordinals = [r["record_ordinal"] for r in rows]
            assert ordinals == sorted(set(ordinals))
        group, terminal, records = next((group, terminal, records) for group, (kind, terminal, records)
                                        in activities.items() if kind == "acp_prompt")
        assert terminal == "success"
        assert [r["disposition"] for r in records] == [
            "open", "session_id_hash", "prompt", "tool_call", "permission_request", "permission_decision",
            "tool_call_update", "tool_call_update", "stop_reason", "final_text_hash", "scalar",
        ]
        assert records[-3]["value"] == "end_turn"
        assert len(records[-2]["value"]) == 64
        scalar = {key: value for _, key, value in _v2_obj_map(records[-1]["value"])}
        assert scalar["text"] == REDACTED_SECRET
        assert scalar["fragments"] == ["a", [["a", [8, 23]], ["a", [9, 40]]]]
        assert "sample.txt" in str(records[4])
        assert secret not in str(records)
        assert "fixture-nested-secret" not in str(records)
        assert result_secret not in str(records)
        assert REDACTED_SECRET in str(records)
        assert "lines" in str(records[6]) and "two" in str(records[6])
        assert records[7]["content_incomplete"] and records[7]["value"] is None
        _inspect_no_secret_leak(env.telemetry_dir, None, (secret.encode(), result_secret.encode(), b"fixture-nested-secret"))

        replacement = _delete_owner(env.home, replace=True)
        assert reader.completed_attempt_output(env.home, env.owner, group).status == "deleted"
        assert reader.completed_attempt_output(env.home, replacement, group).status == "unavailable"
        env.writer.request_owner_purge()
        deadline = time.monotonic() + hang_guard()
        while True:
            with closing(sqlite3.connect(database_path(env.home))) as db:
                counts = tuple(db.execute(f"SELECT count(*) FROM {table}").fetchone()[0]
                               for table in ("output_attempts", "output_refs", "content_blobs"))
            if counts == (0, 0, 0):
                break
            assert time.monotonic() < deadline, counts  # test-contract: latency bounded maintenance wait
            await asyncio.sleep(0.02)  # test-contract: latency bounded maintenance runs asynchronously


@pytest.mark.asyncio
@pytest.mark.parametrize("mcp", [False, True], ids=["native", "mcp"])
async def test_native_tool_activity_keeps_parallel_results_and_cancellation_separate(tmp_path, mcp, output_attempt_ids):
    from types import SimpleNamespace

    from tests.support.owned import await_or_fail
    from zeta.core.tool_dispatch import execute_owned_tool
    from zeta.protocol.types import ToolCall, ToolResult
    from zeta.telemetry import Telemetry

    ready = asyncio.Event()
    blocker = asyncio.Event()

    class Registry:
        def is_mcp_tool(self, _name):
            return mcp

        async def execute(self, call, **_options):
            if call.id == "cancel":
                ready.set()
                await await_or_fail(blocker.wait(), what="cancelled handler")
            return {"content": [{"type": "text", "text": "exact result"}],
                    "structuredContent": {"password": "fixture-result-secret"},
                    "isError": call.id == "error"}

    def validate(value, call_id):
        return ToolResult(call_id, value["content"][0]["text"])

    with _capture_env(tmp_path, use_default_socket=True) as env:
        loop = SimpleNamespace(tool_registry=Registry(), telemetry=Telemetry.disabled(), capture_recorder=env.recorder,
                               conversation_id="session:1", agent_profile="fixture")
        task = asyncio.create_task(execute_owned_tool(loop, ToolCall("cancel", "example", {"count": 1}), validate))
        try:
            await await_or_fail(ready.wait(), what="first tool started")
            result = await execute_owned_tool(loop, ToolCall("ok", "example", {
                "count": 2, "credential": "fixture-argument-secret",
            }), validate)
            assert result.content == "exact result"
            await execute_owned_tool(loop, ToolCall("error", "example", {"count": 3}), validate)
        finally:
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await await_or_fail(task, what="cancelled handler exits")
        assert len(output_attempt_ids) == len(set(output_attempt_ids)) == 3
        await _fence_output_writer()
        outputs = await asyncio.to_thread(_read_completed_outputs, env, output_attempt_ids)
        activities = [_activity_details(output) for output in outputs.values()]
        done = {terminal: records for kind, terminal, records in activities if kind == "native_tool"}
        assert set(done) == {"success", "failed", "cancelled"}
        assert len(activities) == 3
        assert [r["disposition"] for r in done["failed"]] == ["open", "arguments", "result"]
        assert [r["disposition"] for r in done["cancelled"]] == ["open", "arguments"]
        assert [r["disposition"] for r in done["success"]] == ["open", "arguments", "result"]
        assert "exact result" in str(done["success"][-1]["value"])
        assert "fixture-argument-secret" not in str(done)
        assert "fixture-result-secret" not in str(done)


@pytest.mark.asyncio
@pytest.mark.parametrize(("scenario", "kind", "terminal", "observed"), [
    ("ordinary", None, "success", "agent_thought_chunk"),
    ("future-update", None, "success", "unknown_update"),
    ("unoffered_update", "acp_protocol", "failed", "unsupported_update"),
    ("agent-error", "acp_agent_error", "failed", "error_kind"),
    ("auth", "acp_auth_required", "refused", "error_kind"),
    ("exit", "acp_protocol", "process_exit", None),
    ("controls-telemetry", None, "cancelled", "permission_request"),
])
async def test_acp_activity_terminal_matrix(tmp_path, scenario, kind, terminal, observed, output_attempt_ids):
    from tests.support.owned import await_or_fail
    from zeta.acp.client import ACPError
    from zeta.acp.config import ACPAgentConfig
    from zeta.acp.session import ACPSession
    from zeta.core.approval import ApprovalDecision

    fixture = Path(__file__).parents[1] / "fixtures" / "acp_agent.py"
    entered, settling, release = asyncio.Event(), asyncio.Event(), asyncio.Event()

    async def approve(_operation, signal):
        entered.set()
        await await_or_fail(signal.wait(), what="permission abort")
        settling.set()
        await await_or_fail(release.wait(), what="permission cleanup release")
        return ApprovalDecision.DENY

    async def commit(_record):
        pass

    with _capture_env(tmp_path, use_default_socket=True) as env:
        child = (env.home / "sessions" / "session" / "agents" / "1").resolve()
        child.mkdir(parents=True)
        session = ACPSession(child, approve, recorder=env.recorder)
        try:
            await session.start(ACPAgentConfig(sys.executable, (str(fixture), scenario)),
                                str(child), "session:1", "agy", commit)
            prompt = session.prompt("fixture task", lambda _: None, lambda _: None)
            if terminal == "cancelled":
                work = asyncio.create_task(prompt)
                try:
                    await await_or_fail(entered.wait(), what="permission request")
                    work.cancel()
                    await await_or_fail(settling.wait(), what="permission cleanup")
                    work.cancel()
                    assert not work.done()
                finally:
                    release.set()
                    with pytest.raises(asyncio.CancelledError):
                        await await_or_fail(work, what="prompt cancellation")
            elif kind:
                with pytest.raises(ACPError) as failure:
                    await await_or_fail(prompt, what="failed ACP prompt")
                assert failure.value.kind == kind
                if terminal == "process_exit":
                    # Let the process-exit producer finish before close cancels its watcher.
                    _, exit_watcher = session.tasks
                    await await_or_fail(exit_watcher, what="ACP process exit watcher")
            else:
                assert (await await_or_fail(prompt, what="completed ACP prompt")).endswith("fixture task")
        finally:
            await session.close()
        assert len(output_attempt_ids) == len(set(output_attempt_ids)) == 2
        await _fence_output_writer()
        outputs = await asyncio.to_thread(_read_completed_outputs, env, output_attempt_ids)
        activities = [_activity_details(output) for output in outputs.values()]
        assert sorted((k, t) for k, t, _ in activities) == [
            ("acp_process", "process_exit" if terminal == "process_exit" else "closing"),
            ("acp_prompt", terminal),
        ]
        [records] = [rows for k, _, rows in activities if k == "acp_prompt"]
        thoughts = [{key: value for _, key, value in _v2_obj_map(r["value"])}
                    for r in records if r["disposition"] == "scalar"]
        thoughts = [r for r in thoughts if r["channel"] == ["a", ["agent_thought_chunk"]]]
        if observed:
            matching = [r for r in records if r["disposition"] == observed]
            if observed == "agent_thought_chunk":
                matching = thoughts
            assert matching, f"missing {observed} in durable prompt activity"
            if observed == "agent_thought_chunk":
                assert matching[0]["text"] == "thinking"
            if observed == "unknown_update":
                safe, oversized = matching
                assert "future_update" in str(safe["value"]) and REDACTED_SECRET in str(safe["value"])
                assert oversized["content_incomplete"] and oversized["value"] is None
                [thought] = thoughts
                assert thought["text"] == REDACTED_SECRET
                first, last = [fragment[1][0] for fragment in thought["fragments"][1]]
                assert first < safe["record_ordinal"] < oversized["record_ordinal"] < last
                _inspect_no_secret_leak(env.telemetry_dir, None, (b"future-fixture-secret", b"sk-" + b"D" * 40))
            if observed == "error_kind":
                assert [r["value"] for r in matching] == [kind]


@pytest.mark.asyncio
@pytest.mark.parametrize(("refusal", "reason"), [("active", "output_active_limit"), ("cap", "capacity_refused")])
async def test_acp_activity_refusal_keeps_terminal_receipts(tmp_path, refusal, reason, output_attempt_ids):
    from zeta.acp.config import ACPAgentConfig
    from zeta.acp.session import ACPSession

    fixture = Path(__file__).parents[1] / "fixtures" / "acp_agent.py"

    async def commit(_record):
        pass

    with _capture_env(tmp_path, max_bytes=1 if refusal == "cap" else MAX_BYTES, use_default_socket=True) as env:
        child = (env.home / "sessions" / "session" / "agents" / "1").resolve()
        child.mkdir(parents=True)
        session = ACPSession(child, recorder=env.recorder)
        with _hold_output_slots(env, refusal):
            first_activity = len(output_attempt_ids)
            try:
                await session.start(ACPAgentConfig(sys.executable, (str(fixture), "ordinary")),
                                    str(child), "session:1", "agy", commit)
                assert (await session.prompt("fixture task", lambda _: None, lambda _: None)).endswith("fixture task")
            finally:
                await session.close()
            attempts = output_attempt_ids[first_activity:]
            assert len(attempts) == len(set(attempts)) == 2
            await _fence_output_writer()
            outputs = await asyncio.to_thread(_read_completed_outputs, env, attempts)
            assert sorted(output.terminal for output in outputs.values()) == ["closing", "success"]
            for output in outputs.values():
                assert output.records == ()
                assert output.incomplete_reason == reason
            # A receipt-only ACP series is still found from its child run.
            with closing(sqlite3.connect(database_path(env.home))) as db:
                rows = db.execute(
                    "SELECT series_kind,child_run_id,tool_activity_id,next_ordinal,incomplete_reason FROM output_attempts "
                    "WHERE group_id IN (?,?)", attempts,
                ).fetchall()
            assert sorted(rows) == [("acp_process", "session:1", None, 0, reason), ("acp_prompt", "session:1", None, 0, reason)]


_LONG_RUN_ID = "r" * 64 + ":1234567890" * 7  # grammar-valid, but 141 bytes


@pytest.mark.parametrize(("wire", "valid"), [
    ({"kind": "provider_attempt"}, True),
    ({"kind": "native_tool"}, True),
    ({"kind": "effect", "tool_activity_id": "a" * 32}, True),
    ({"kind": "acp_process", "child_run_id": "root:1"}, True),
    ({"kind": "acp_prompt", "child_run_id": "root:1:2"}, True),
    ({"kind": "acp_prompt", "child_run_id": "r" * 64 + ":1" * 16}, True),
    ({"kind": "acp_prompt"}, False),
    ({"kind": "acp_process", "child_run_id": None}, False),
    ({"kind": "effect"}, False),
    ({"kind": "effect", "tool_activity_id": None}, False),
    ({"kind": "native_tool", "child_run_id": "root:1"}, False),
    ({"kind": "effect", "tool_activity_id": "a", "child_run_id": "root:1"}, False),
    ({"kind": "provider_attempt", "extra": 1}, False),
    ({"kind": "acp_prompt", "child_run_id": "root"}, False),
    ({"kind": "acp_prompt", "child_run_id": "root" + ":1" * 17}, False),
    ({"kind": "acp_prompt", "child_run_id": _LONG_RUN_ID}, False),
    ({"kind": "acp_prompt", "child_run_id": 7}, False),
    ({"kind": "effect", "tool_activity_id": "a" * 129}, False),
    ({"kind": "bogus"}, False),
    ({}, False),
    (["provider_attempt"], False),
])
def test_series_join_wire_is_closed_and_shared(wire, valid):
    from zeta.telemetry.capture_client import SeriesJoin

    if valid:
        series = SeriesJoin.from_wire(wire)
        series.validate()
        assert series.to_wire() == wire
    else:
        with pytest.raises(ValueError):
            SeriesJoin.from_wire(wire)
    # Construction never raises; only validate() does.
    assert SeriesJoin("acp_prompt").to_wire() == {"kind": "acp_prompt"}
    with pytest.raises(ValueError):
        SeriesJoin("acp_prompt").validate()


def _send_output_frame(env: _CaptureEnv, frame_type: FrameType, header: dict[str, object], rows: list | None) -> str | None:
    import socket

    from zeta.telemetry.capture_client import recv_frame

    payload = json.dumps(header).encode() + (b"" if rows is None else b"\n" + json.dumps(rows).encode())
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as conn:
        conn.settimeout(hang_guard())
        conn.connect(str(env.socket_path))
        conn.sendall(encode_frame(frame_type, payload))
        kind, body = recv_frame(conn)
    return None if kind is FrameType.COMPLETE else json.loads(body)["reason"]


# kind -> (its series, a different series for the same attempt)
_SERIES_CASES = {
    "provider_attempt": ({"kind": "provider_attempt"}, {"kind": "native_tool"}),
    "native_tool": ({"kind": "native_tool"}, {"kind": "provider_attempt"}),
    "effect": ({"kind": "effect", "tool_activity_id": "activity_1"}, {"kind": "effect", "tool_activity_id": "activity_2"}),
    "acp_process": ({"kind": "acp_process", "child_run_id": "session:1"}, {"kind": "acp_process", "child_run_id": "session:2"}),
    "acp_prompt": ({"kind": "acp_prompt", "child_run_id": "session:1:2"}, {"kind": "acp_process", "child_run_id": "session:1:2"}),
}


@pytest.mark.parametrize("route", ["batch", "receipt", "batch_then_receipt"])
@pytest.mark.parametrize("kind", list(_SERIES_CASES))
def test_series_header_projection_is_identical_on_every_route(tmp_path, kind, route):
    """A series row is created by a first batch, by a receipt alone, or by a batch then a receipt."""

    from zeta.telemetry import effects
    from zeta.telemetry.owner import owner_to_wire

    series, other = _SERIES_CASES[kind]
    attempt = "effect_" + "0" * 24 if kind == "effect" else "series-1"
    if kind == "effect":
        link = effects.EffectLink("activity_1", "call_1")
        spec = effects.FileEffectSpec("file", "edit", effects.NormalizedPath("home", ("f.txt",)), "atomic_replace", 1, 2, 4)
        opened = {"disposition": "open", "record_ordinal": 0, "observed_ns": 1, "value": effects._record(spec, link, spec)}
        sealed = {"disposition": "terminal_facts", "record_ordinal": 1, "observed_ns": 2,
                  "value": effects._record(spec, link, effects.FileSuccess("success", "durable"))}
        rows_open, rows_full = [opened], [opened, sealed]
    else:
        rows_open = [{"disposition": "open", "record_ordinal": 0, "value": "opened"}]
        rows_full = [*rows_open, {"disposition": "accepted", "record_ordinal": 1, "value": "done"}]
    steps = {
        "batch": [(FrameType.OUTPUT_BATCH, "success", {"ordinal": 0}, rows_full)],
        "receipt": [(FrameType.OUTPUT_RECEIPT, "refused", {"reason": "output_active_limit"}, None)],
        "batch_then_receipt": [(FrameType.OUTPUT_BATCH, None, {"ordinal": 0}, rows_open),
                               (FrameType.OUTPUT_RECEIPT, "partial", {"reason": "telemetry_queue_budget"}, None)],
    }[route]
    terminal, reason = steps[-1][1], steps[-1][2].get("reason")

    with _capture_env(tmp_path) as env:
        def send(step, join, group=attempt):
            frame_type, step_terminal, detail, rows = step
            header = {**owner_to_wire(env.owner), "attempt_id": group, "terminal": step_terminal,
                      "pid": os.getpid(), "birth": [], **detail}
            if join is not None:
                header["series"] = join
            return _send_output_frame(env, frame_type, header, rows)

        def stored():
            with closing(sqlite3.connect(database_path(env.home))) as db:
                return db.execute(
                    "SELECT series_kind,child_run_id,tool_activity_id,terminal,incomplete_reason,next_ordinal "
                    "FROM output_attempts WHERE group_id=?", (attempt,),
                ).fetchall()

        # An effect kind needs an effect attempt id, and only an effect attempt id carries it.
        mismatched = "plain-1" if kind == "effect" else "effect_" + "1" * 24
        assert send(steps[0], series, mismatched) == "content_invalid"
        assert send(steps[0], None) == "content_invalid"
        for step in steps:
            assert send(step, series) is None
        expected = [(kind, series.get("child_run_id"), series.get("tool_activity_id"), terminal, reason,
                     0 if route == "receipt" else 1)]
        assert stored() == expected
        for step in steps:  # an exact replay is idempotent
            assert send(step, series) is None
        assert send(steps[-1], other) not in (None, "content_invalid")
        assert send(steps[-1], None) == "content_invalid"
        assert stored() == expected



def _capture_loss(env: _CaptureEnv) -> dict[str, object]:
    """Closed enum/count pairs that a failed loss assertion prints."""
    sender = sender_for(env.home)
    with closing(sqlite3.connect(database_path(env.home))) as db:
        terminals = collections.Counter(dict(db.execute(
            "SELECT status,COUNT(*) FROM capture_terminals GROUP BY status")))
        # The newest terminals ride the next control batch; they are recorded, not lost.
        terminals.update(entry.status for entry in sender._live.entries)
        return {
            "output_terminal_reason": sorted(db.execute(
                "SELECT terminal,incomplete_reason,COUNT(*) FROM output_attempts GROUP BY 1,2",
            ).fetchall(), key=repr),
            "capture_control_counts": dict(collections.Counter(dict(db.execute(
                "SELECT reason,SUM(count) FROM capture_control_counts GROUP BY reason",
            ))) + collections.Counter(sender._live.counters)),
            "capture_terminals": dict(terminals),
        }


def _wait_terminals(env: _CaptureEnv, count: int) -> None:
    """Wait until ``count`` request captures have a durable terminal; the caller asserts which.

    The receiver transforms one job at a time, so the hang guard covers the
    wait for the next terminal, not the whole queue.
    """
    seen, deadline = -1, 0.0
    while True:
        with closing(sqlite3.connect(database_path(env.home))) as db:
            done = db.execute("SELECT COUNT(*) FROM capture_terminals").fetchone()[0]
        if done >= count:
            return
        if done != seen:
            seen, deadline = done, time.monotonic() + hang_guard()
        elif time.monotonic() >= deadline:
            raise AssertionError(f"no new capture terminal after {done} of {count}: {_capture_loss(env)!r}")
        # test-contract: latency a durable row written by the receiver has no client readiness event, so poll
        time.sleep(0.02)


def _request_rows(env: _CaptureEnv) -> int:
    with closing(sqlite3.connect(database_path(env.home))) as db:
        return db.execute("SELECT COUNT(*) FROM content_attempts WHERE kind='provider_attempt'").fetchone()[0]


# One provider attempt: opening, call and attempt links, seven versions, terminal outcome.
_ATTEMPT_FACTS = ["open", "link", "link", *["version"] * 7, "terminal"]


def _attempt_facts(home: Path, attempts: list[str]) -> dict[str, list[str]]:
    """Each attempt's durable fact kinds in ordinal order, joined through its attempt link."""
    with closing(sqlite3.connect(database_path(home))) as db:
        linked = dict(db.execute(
            "SELECT json_extract(scalar_json,'$.identity'),operation_id FROM fact_records "
            "WHERE record_kind='link' AND subtype='attempt'"))
        facts = {}
        for attempt in attempts:
            rows = db.execute("SELECT ordinal,record_kind FROM fact_records WHERE operation_id=? ORDER BY ordinal",
                              (linked.get(attempt),)).fetchall()
            assert [ordinal for ordinal, _ in rows] == list(range(len(rows))), (attempt, rows)
            facts[attempt] = [kind for _, kind in rows]
        return facts


async def test_twelve_sequential_provider_attempts_preserve_complete_outputs_and_facts_under_real_dispatcher(
    tmp_path: Path, output_attempt_ids: list[str], monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The replay workload: eleven one-frame turns and one forty-frame turn, one at a time.
    frames = [[f"turn {turn}"] for turn in range(11)] + [[f"part {index} " for index in range(39)]]
    captures = []
    begin_final_body = ObservationRecorder.begin_final_body

    def observe_capture(recorder, *args, **kwargs):
        handle = begin_final_body(recorder, *args, **kwargs)
        captures.append(handle)
        return handle

    # test-contract: seam collect each request capture handle to wait for its terminal.
    monkeypatch.setattr(ObservationRecorder, "begin_final_body", observe_capture)

    class ProviderStream(httpx.AsyncByteStream):
        def __init__(self, parts: list[str]) -> None:
            self._parts = parts

        async def __aiter__(self):
            for part in self._parts:
                yield json.dumps({"message": {"content": part}}).encode() + b"\n"
            yield b'{"message":{"content":""},"done":true}\n'

    def upstream(_request):
        return httpx.Response(200, stream=ProviderStream(frames[len(captures) - 1]))

    with _capture_env(tmp_path) as env:
        (env.telemetry_dir / "home-id").write_text("a" * 32 + "\n")
        async with httpx.AsyncClient(transport=httpx.MockTransport(upstream)) as client:
            backend = ollama.OllamaBackend(client=client)
            for parts in frames:
                with logical_call_scope(recorder=env.recorder, logical_owner_class="session",
                                        socket_path=env.socket_path):
                    text = "".join([event.delta async for event in backend._complete_once((), ()) if event.delta])
                assert text == "".join(parts)
                # As in the replay, the model reply takes longer than the request capture.
                assert (await asyncio.to_thread(settle, env.home, env.owner, captures[-1])).status == "available"
        assert len(output_attempt_ids) == len(set(output_attempt_ids)) == len(captures) == 12
        assert await asyncio.to_thread(drain_capture, hang_guard())

        loss = await asyncio.to_thread(_capture_loss, env)
        assert loss == {
            "output_terminal_reason": [("success", None, 12)],
            "capture_control_counts": {},
            "capture_terminals": {"available": 12},
        }, repr(loss)
        facts = await asyncio.to_thread(_attempt_facts, env.home, output_attempt_ids)
        for attempt, parts in zip(output_attempt_ids, frames, strict=True):
            assert facts[attempt] == _ATTEMPT_FACTS, facts[attempt]
            result = await asyncio.to_thread(reader.completed_attempt_output, env.home, env.owner, attempt)
            assert result.status == "available" and result.content.terminal == "success", result
            assert result.content.incomplete_reason is None, result
            records = [{k: v for _, k, v in _v2_obj_map(record)} for record in result.content.records]
            [scalar] = [record for record in records if record.get("disposition") == "scalar"]
            assert {k: v for _, k, v in _v2_obj_map(scalar["value"])}["text"] == "".join(parts)


async def test_back_to_back_replay_turns_capture_every_request_and_output_without_loss(
    tmp_path: Path, output_attempt_ids: list[str], monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The replay at its stub's latency: twelve turns back to back, each with a
    # large request, and no turn waits for its request capture.
    frames = [[f"turn {turn}"] for turn in range(11)] + [[f"part {index} " for index in range(39)]]
    history = [Message(MessageRole.USER, [TextContent("history " * 80_000)])]
    captures = []
    begin_final_body = ObservationRecorder.begin_final_body

    def observe_capture(recorder, *args, **kwargs):
        handle = begin_final_body(recorder, *args, **kwargs)
        captures.append(handle)
        return handle

    # test-contract: seam collect each request capture handle to wait for its upload.
    monkeypatch.setattr(ObservationRecorder, "begin_final_body", observe_capture)

    class ProviderStream(httpx.AsyncByteStream):
        def __init__(self, parts: list[str]) -> None:
            self._parts = parts

        async def __aiter__(self):
            for part in self._parts:
                yield json.dumps({"message": {"content": part}}).encode() + b"\n"
            yield b'{"message":{"content":""},"done":true}\n'

    def upstream(_request):
        return httpx.Response(200, stream=ProviderStream(frames[len(captures) - 1]))

    with _capture_env(tmp_path) as env:
        (env.telemetry_dir / "home-id").write_text("a" * 32 + "\n")
        async with httpx.AsyncClient(transport=httpx.MockTransport(upstream)) as client:
            backend = ollama.OllamaBackend(client=client)
            for parts in frames:
                with logical_call_scope(recorder=env.recorder, logical_owner_class="session",
                                        socket_path=env.socket_path):
                    text = "".join([event.delta async for event in backend._complete_once(history, ()) if event.delta])
                assert text == "".join(parts)
        for handle in captures:
            await asyncio.to_thread(handle.wait, hang_guard())
        assert await asyncio.to_thread(drain_capture, hang_guard())
        await asyncio.to_thread(_wait_terminals, env, 12)
        loss = await asyncio.to_thread(_capture_loss, env)
        assert len(output_attempt_ids) == len(captures) == 12, repr(loss)
        assert (loss["capture_terminals"], loss["output_terminal_reason"], loss["capture_control_counts"]) == (
            {"available": 12}, [("success", None, 12)], {}), repr(loss)
        assert _request_rows(env) == 12


def test_output_leases_do_not_consume_fact_dispatch_capacity(tmp_path: Path) -> None:
    from zeta.telemetry.final_body import observe_final_body

    with _capture_env(tmp_path) as env:
        (env.telemetry_dir / "home-id").write_text("a" * 32 + "\n")
        # Fifteen attempts still stream their outputs while one more attempt starts
        # and the ordered writer is busy, so every offered fact waits in its lane.
        gate = threading.Event()
        busy = _WRITER.submit(gate.wait, hang_guard())
        held = [env.recorder.begin_attempt_output(f"held-{index}", _facts(0), socket_path=env.socket_path)
                for index in range(15)]
        try:
            assert all(output.admitted for output in held)
            with logical_call_scope(recorder=env.recorder, logical_owner_class="session",
                                    socket_path=env.socket_path) as call:
                output = observe_final_body(b'{"model":"m"}', endpoint_class="chat", serializer_version="v2",
                                            adapter="ollama", provider="ollama", model="m")
                assert output is not None and output.admitted
                attempt = output.attempt_id
                output.finish("success")
                assert call.recorder is env.recorder
        finally:
            for index, lease in enumerate(held):
                lease.observe("accepted", {"index": index})
                lease.finish("success")
            gate.set()
            busy.result(hang_guard())
        assert drain_capture(hang_guard())
        loss = _capture_loss(env)
        assert loss["capture_control_counts"] == {}, repr(loss)
        assert loss["output_terminal_reason"] == [("success", None, 16)], repr(loss)
        kinds = _attempt_facts(env.home, [attempt])[attempt]
        assert kinds == _ATTEMPT_FACTS, kinds


def test_shutdown_sends_admitted_capture_before_the_exporter_stops(tmp_path: Path) -> None:
    from zeta.telemetry import Telemetry

    exported = []

    class Exporter:
        def shutdown(self) -> None:
            exported.append(reader.completed_attempt_output(env.home, env.owner, "last").status)

    with _capture_env(tmp_path) as env:
        gate = threading.Event()
        busy = _WRITER.submit(gate.wait, hang_guard())
        try:
            output = env.recorder.begin_attempt_output("last", _facts(0), socket_path=env.socket_path)
            output.observe("accepted", "last reply")
            output.finish("success")
            assert not drain_capture(0), "the admitted output waits behind the busy writer"
            shutdown = threading.Thread(target=Telemetry(Exporter()).shutdown)
            shutdown.start()
        finally:
            gate.set()
        busy.result(hang_guard())
        shutdown.join(hang_guard())
        assert not shutdown.is_alive()
        assert exported == ["available"]
