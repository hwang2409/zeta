"""Real provider workloads for the capture gate; only upstream HTTP is synthetic."""
from __future__ import annotations

import base64
import gzip
import json
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from time import monotonic_ns

import httpx

from tests.support.capture import settle
from tests.support.credentials import named_account_credentials
from tests.support.provider_peers import (
    FakeCodexCredential,
    FakeOAuthAnthropicCredential,
    FakeStreamWriter,
    anthropic_sse_response,
    codex_jwt,
    codex_sse_response,
    ollama_ndjson_response,
)
from zeta.core.abort import AbortSignal
from zeta.media.image_policy import ANTHROPIC_IMAGE_POLICY, CODEX_IMAGE_POLICY
from zeta.oauth import OAuthTokens
from zeta.protocol.types import (
    CODEX_OUTPUT_ITEMS_METADATA,
    ImageContent,
    Message,
    MessageRole,
    TextContent,
)
from zeta.providers.anthropic import AnthropicBackend
from zeta.providers.codex import CodexBackend
from zeta.providers.completion import (
    CompletionControl,
    CompletionRetryBudget,
    ResetPolicy,
)
from zeta.providers.ollama import OllamaBackend
from zeta.subscription_proxy.codex_wire import CodexWire
from zeta.subscription_proxy.request import BODY
from zeta.telemetry.final_body import logical_call_scope
from zeta.telemetry.lexical import REDACTED_SECRET
from zeta.tools.websearch import codex as websearch

ESCAPES = 'safe \\"é\n\t '
CANARY = 'sk-ant-api03-' + 'ZetaSyntheticGateCanary1234567890' * 3
DATA_URL = 'data:image/png;base64,'
PROVIDERS = ('anthropic', 'codex', 'ollama', 'raw', 'websearch')
MATRIX = ('anthropic', 'anthropic_multi', 'codex', 'codex_multi', 'codex_normalized', 'ollama', 'escape_large',
          'raw_connect', 'raw_auth', 'raw_transient', 'websearch')


def image_text(size: int) -> str:
    # The final-body adapter checks the PNG signature and IHDR dimensions. No live
    # provider or image decoder consumes the synthetic pixels.
    header = b'\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\0\0\0\1\0\0\0\1'
    encoded = base64.b64encode(header).decode()
    return encoded + 'A' * (size // 4 * 4 - len(encoded))


def raw_body(*, full: bool) -> bytes:
    # Stay below the proxy's per-scalar limit while making the entire body exactly BODY.
    item = json.dumps(ESCAPES * 1024, ensure_ascii=False).encode()
    head = b'{"model":"gpt-5.4","stream":true,"input":"gate","canary":"' + CANARY.encode() + b'","padding":['
    size = BODY if full else len(head) + 5
    count, remainder = divmod(size - len(head) - len(b'"x"]}'), len(item) + 1)
    return head + (item + b',') * count + b'"x' + b'x' * remainder + b'"]}'


def expected_tree(value):
    """Fixture oracle: preserve every safe scalar, key, order and array element."""
    if isinstance(value, dict):
        return ['o', [[i, REDACTED_SECRET if k in ('max_tokens', 'budget_tokens') else k,
                       REDACTED_SECRET if k in ('max_tokens', 'budget_tokens') else expected_tree(v)]
                      for i, (k, v) in enumerate(value.items())]]
    if isinstance(value, list):
        return ['a', [expected_tree(v) for v in value]]
    if isinstance(value, str) and (CANARY in value or value.startswith('x-anthropic-billing-header:')):
        return REDACTED_SECRET
    return value


@dataclass(frozen=True)
class Send:
    started_ns: int
    wire_ns: int
    body_id: int  # id() of the bytes on the wire; the observed object itself only for identity sends
    size: int  # identity (pre-encoding) bytes: the size telemetry observes and leases
    body: bytes | None  # bytes on the wire, as sent
    wire_size: int
    encoding: str | None = None

    def identity_body(self) -> bytes:
        """The serialized request before content encoding (gzip checks its CRC and length)."""
        return gzip.decompress(self.body) if self.encoding == 'gzip' else self.body

    def carries(self, offer) -> bool:
        """The offered body is what reached the wire.

        Identity sends pass the observed object itself. A gzip send carries new bytes, so it
        matches on identity size; verify_available also compares the decoded content.
        """
        if self.encoding is None:
            return offer.body_id == self.body_id
        return offer.facts.wire_bytes == self.size


class _WebClient:
    def __init__(self, client):
        self.client = client

    @asynccontextmanager
    async def codex(self, _timeout):
        yield self.client


class ProviderWorkload:
    """One prepared call shape. prepare outside timing; send through the real adapter."""

    def __init__(self, case: str, home: Path, *, full: bool, num_ctx: int):
        self.case = case
        self.provider = 'codex' if case == 'escape_large' else case.split('_')[0]
        self.home = home
        self.num_ctx = num_ctx
        self.raw = raw_body(full=full) if self.provider == 'raw' else None
        self.credentials = None
        if self.provider in ('raw', 'websearch'):
            self.credentials = named_account_credentials(home, 'codex', 'gate')
            self.credentials.save(OAuthTokens(codex_jwt('gate'), 'gate-refresh', 4_000_000_000))
        scale = max(8, min(num_ctx // 32, 8192)) if full and self.provider == 'ollama' else 8
        self.query = ESCAPES * scale + CANARY
        blocks = [TextContent(self.query)]
        if case == 'escape_large':
            # >32 MiB of escaped wire text across bounded scalars, not an image proxy.
            blocks += [TextContent(ESCAPES * (262_144 if full else 8)) for _ in range(12)]
        replay_items = []
        if case in ('anthropic', 'anthropic_multi', 'codex', 'codex_multi', 'codex_normalized') and (full or case.endswith('_multi')):
            assert ANTHROPIC_IMAGE_POLICY.max_wire_size is not None and CODEX_IMAGE_POLICY.max_wire_size is not None
            # A plain PNG data URL length is 22 modulo 4. A replayed URL with a
            # media parameter can reach the exact 20 MiB boundary with valid base64.
            prefix = 'data:image/png;x=zta;base64,' if case in ('codex', 'codex_multi') else DATA_URL
            limit = (ANTHROPIC_IMAGE_POLICY.max_wire_size if self.provider == 'anthropic'
                     else CODEX_IMAGE_POLICY.max_wire_size - len(prefix))
            for i in range(2 if case.endswith('_multi') else 1):
                # Different tails detect a lost/reordered image; preserve length and valid base64.
                data = image_text(limit if full else 130)
                if i:
                    data = data[:32] + 'B' + data[33:]
                if case in ('codex', 'codex_multi'):
                    replay_items.append({'type': 'message', 'role': 'user',
                                         'content': [{'type': 'input_image', 'image_url': prefix + data}]})
                else:
                    blocks.append(ImageContent(data, 'image/png'))
        self.messages = [Message(MessageRole.USER, blocks)]
        if replay_items:
            self.messages[:0] = [Message(MessageRole.ASSISTANT, [], metadata={CODEX_OUTPUT_ITEMS_METADATA: replay_items})]
        self.tools = [{'name': 'gate_tool', 'description': ESCAPES * scale,
                       'parameters': {'type': 'object', 'properties': {'text': {'type': 'string', 'description': ESCAPES}}}}]
        self.system = 'gate context ' + ESCAPES * scale

    async def send(self, recorder=None, *, socket_path=None, keep_body=False, after_send=None):
        sent = []
        started = 0

        async def upstream(request):
            stamp = monotonic_ns()  # first instruction at the HTTP transport seam
            if 'oauth/token' in str(request.url):
                return httpx.Response(200, json={'access_token': codex_jwt('gate'),
                                                 'refresh_token': 'gate-rotated', 'expires_in': 3600})
            body = request.content
            encoding = request.headers.get('content-encoding')
            if encoding == 'gzip':
                if body[:2] != b'\x1f\x8b':
                    raise RuntimeError('content-encoding: gzip without a gzip body')
                size = int.from_bytes(body[-4:], 'little')  # gzip ISIZE; identity_body() verifies it
            elif encoding is None:
                size = len(body)
            else:
                raise RuntimeError(f'unexpected content-encoding: {encoding}')
            sent.append(Send(started, stamp, id(body), size, body if keep_body else None, len(body), encoding))
            if after_send is not None:
                await after_send(len(sent))
            if len(sent) == 1 and self.case == 'ollama_reset':
                class BrokenOutput(httpx.AsyncByteStream):
                    async def __aiter__(self):
                        yield b'{"message":{"role":"assistant","content":"partial"},"done":false}\n'
                        raise httpx.ReadError('synthetic stream disconnect', request=request)

                return httpx.Response(200, stream=BrokenOutput())
            if len(sent) == 1:
                if self.case == 'raw_connect':
                    raise httpx.ConnectError('synthetic connect failure', request=request)
                if self.case == 'raw_auth':
                    return httpx.Response(401, headers={'content-length': '0'}, content=b'')
                if self.case == 'raw_transient':
                    return httpx.Response(503, headers={'content-length': '0'}, content=b'')
            return {'anthropic': anthropic_sse_response, 'ollama': ollama_ndjson_response}.get(
                self.provider, codex_sse_response)()

        async with httpx.AsyncClient(transport=httpx.MockTransport(upstream), trust_env=False) as client:
            if self.provider == 'raw':
                wire = CodexWire(self.credentials, _client=client, capture_home=self.home if recorder else None,
                                 capture_socket_path=socket_path)
                writer = FakeStreamWriter()
                started = monotonic_ns()
                await wire.exchange(self.raw, writer, lambda: False)
                if not writer.chunks or not writer.chunks[0].startswith(b'HTTP/1.1 200 '):
                    raise RuntimeError('fixture raw proxy did not return a successful response')
            elif self.provider == 'websearch':
                with logical_call_scope(recorder=recorder, logical_owner_class='session', socket_path=socket_path):
                    started = monotonic_ns()
                    result = await websearch.search(self.query, AbortSignal(), home=self.home,
                                                    account=self.credentials.account, web_clients=_WebClient(client))
                if result.answer != 'ok':
                    raise RuntimeError('fixture websearch did not return the upstream answer')
            else:
                if self.provider == 'anthropic':
                    backend = AnthropicBackend(model='claude-sonnet-4-6', token_store=FakeOAuthAnthropicCredential(),
                                               client=client, oauth_compat_setting=True)
                elif self.provider == 'codex':
                    backend = CodexBackend(model='gpt-5.4', token_store=FakeCodexCredential(self.home), client=client)
                else:
                    backend = OllamaBackend(model='qwen3:8b', base_url='http://127.0.0.1:11434', client=client,
                                            model_context_window=self.num_ctx, token_budget=self.num_ctx)
                control = CompletionControl(None, ResetPolicy.ALLOW_ASSISTANT_RESET, CompletionRetryBudget(), None)
                messages = [Message(MessageRole.SYSTEM, [TextContent(self.system)]), *self.messages]
                with logical_call_scope(recorder=recorder, logical_owner_class='session', socket_path=socket_path):
                    started = monotonic_ns()
                    events = [event async for event in backend.complete(messages, self.tools, control=control)]
                if self.case == 'ollama_reset':
                    assert [event.type.name for event in events].count('ASSISTANT_RESET') == 1
                if not any(event.type.name == 'MESSAGE_END' for event in events):
                    raise RuntimeError('fixture completion did not reach message end')
        if len(sent) != (2 if self.case.startswith('raw_') or self.case == 'ollama_reset' else 1):
            raise RuntimeError('fixture model send/replay count mismatch')
        return sent


@dataclass(frozen=True)
class Offer:
    owner: object
    attempt: str
    facts: object
    lease: object
    handle: object
    body_id: int


@asynccontextmanager
async def observed_offers(*, before_offer=None):
    """Record lease identity and handles, never copy or retain a second body."""
    from unittest.mock import patch

    from zeta.telemetry.recorder import ObservationRecorder

    offers = []
    original = ObservationRecorder.begin_final_body

    def observe(self, owner, attempt, lease, facts, **kwargs):
        if before_offer is not None:
            before_offer()
        identity = id(lease._view.obj)
        handle = original(self, owner, attempt, lease, facts, **kwargs)
        offers.append(Offer(owner, attempt, facts, lease, handle, identity))
        return handle

    with patch.object(ObservationRecorder, 'begin_final_body', observe):
        try:
            yield offers
        finally:
            for offer in offers:
                if not offer.handle.done:
                    offer.handle.cancel()


def verify_available(home, sends, offers, *, timeout):
    from zeta.telemetry.receiver import reader

    if len(sends) != len(offers) or len({offer.attempt for offer in offers}) != len(sends):
        raise RuntimeError('expected a distinct offer per model send')
    if len({offer.facts.group_id for offer in offers}) != 1:
        raise RuntimeError('replays did not share a logical call')
    rows = []
    for ordinal, (sent, offer) in enumerate(zip(sends, offers, strict=True)):
        terminal = settle(home, offer.owner, offer.handle, timeout)
        if not (terminal.status == 'available' and terminal.attempt_id == offer.attempt
                and offer.lease.released and offer.lease.read_passes == 1
                and offer.lease.total_bytes_read == sent.size and offer.facts.wire_bytes == sent.size
                and offer.facts.attempt_ordinal == ordinal and sent.carries(offer)):
            raise RuntimeError(f'wrong capture or lease receipt: {terminal.status}, wire_bytes={sent.size}')
        status, manifest = reader.attempt_manifest(home, offer.owner, offer.attempt)
        readback = reader.observation_content(home, offer.owner, offer.facts.group_id, 'provider_attempt', ordinal)
        if not (status == readback.status == 'available' and manifest.representation_version == 2
                and manifest.attempt_id == offer.attempt and manifest.blob_hash == terminal.redacted_hash
                and manifest.safe_facts == offer.facts.to_safe_dict()
                and manifest.canonical_bytes == terminal.canonical_bytes):
            raise RuntimeError('missing or inconsistent committed attempt/readback')
        expected = expected_tree(json.loads(sent.identity_body()))
        if readback.content != expected:
            raise RuntimeError('canonical readback differs from complete redacted wire tree')
        rows.append({'attempt': offer.attempt, 'status': terminal.status, 'wire_bytes': sent.size,
                     'redacted_sha256': terminal.redacted_hash, 'canonical_bytes': terminal.canonical_bytes,
                     'read_bytes': offer.lease.total_bytes_read,
                     'facts': manifest.safe_facts})
    return rows
